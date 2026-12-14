from typing import Any, Callable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from sklearn.metrics import confusion_matrix, f1_score, roc_curve
from torch import nn

import vision_trains.core.model.utils
from vision_trains import constants
from vision_trains.core.model.base import BaseVisionLightningModule
from vision_trains.core.model.losses import apply_mixup_cutmix, build_classification_loss
from vision_trains.data_structures import configs as config
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def _compute_batch_f1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute macro F1 score for a batch."""

    y_true = targets.argmax(dim=1) if targets.ndim == 2 else targets.long()
    y_pred = logits.argmax(dim=1)
    return float(
        f1_score(
            y_true.detach().cpu().numpy(),
            y_pred.detach().cpu().numpy(),
            average="macro",
            zero_division=0,
        )
    )


class ClassifierModel(BaseVisionLightningModule):
    """Classifier LightningModule supporting multi-class and imbalanced-data training."""

    def __init__(
        self,
        model_config: config.ModelConfig,
        denorm_fn: Callable | None = None,
        loss_type: constants.LossType | None = None,
        label_smoothing: float = 0.0,
        focal_gamma: float = 2.0,
        class_weights: list[float] | None = None,
        mixup_alpha: float = 0.0,
        cutmix_alpha: float = 0.0,
        eval_output_dir: str | None = None,
        enable_explainability: bool = False,
        enable_error_analysis: bool = False,
        explainability_num_samples: int = 8,
        error_analysis_top_k: int = 16,
        gradcam_target_layer: str | None = None,
    ) -> None:
        """Initialize the ClassifierModel object."""

        super().__init__()

        local_logger.info(
            "Initializing ClassifierModel with config: %s (loss_type=%s)",
            model_config,
            loss_type,
        )

        self._model_config = model_config
        self._denorm_fn = denorm_fn
        self._mixup_alpha = float(mixup_alpha)
        self._cutmix_alpha = float(cutmix_alpha)
        self._eval_output_dir = eval_output_dir
        self._enable_explainability = bool(enable_explainability)
        self._enable_error_analysis = bool(enable_error_analysis)
        self._explainability_num_samples = int(explainability_num_samples)
        self._error_analysis_top_k = int(error_analysis_top_k)
        self._gradcam_target_layer = gradcam_target_layer

        self._classifier = vision_trains.core.model.utils.initialize_classifier(
            model_config=self._model_config,
        )

        self._loss_fn = build_classification_loss(
            loss_type=loss_type,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            focal_gamma=focal_gamma,
        )

        self._y_test_true: torch.Tensor = torch.tensor([], dtype=torch.long)
        self._y_test_pred: torch.Tensor = torch.tensor([], dtype=torch.float32)
        self._x_test_samples: list[torch.Tensor] = []

    def _trainable_parameters(self) -> Iterator[Any]:
        """Return trainable parameters of the underlying classifier."""

        return self._classifier.parameters()

    def _compute_accuracy(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute top-1 classification accuracy."""

        hard_targets = targets.argmax(dim=1) if targets.ndim == 2 else targets.long()
        return (logits.argmax(dim=1) == hard_targets).float().mean()

    def _common_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
        phase: constants.Phase,
    ) -> torch.Tensor:
        """Common step for training and validation."""

        x, y = batch

        if batch_idx == 0 and self.logger is not None:
            x_denorm = self._denorm_fn(x) if self._denorm_fn else x
            grid = torchvision.utils.make_grid(x_denorm)
            self.logger.experiment.add_image(  # type: ignore[union-attr]
                f"sample_images_{phase}",
                grid,
                self.current_epoch,
            )

        if phase is constants.Phase.TRAINING and (self._mixup_alpha > 0.0 or self._cutmix_alpha > 0.0):
            x, y_loss = apply_mixup_cutmix(
                x=x,
                y=y,
                num_classes=self._model_config.num_classes,
                mixup_alpha=self._mixup_alpha,
                cutmix_alpha=self._cutmix_alpha,
            )
        else:
            y_loss = y

        logits = self.forward(x)
        loss = self._loss_fn(logits, y_loss)
        self.log(name=phase(constants.Criterion.LOSS), value=loss, on_step=True, on_epoch=True, batch_size=x.size(0))

        acc = self._compute_accuracy(logits, y_loss)
        self.log(name=phase(constants.Criterion.ACCURACY), value=acc, on_step=True, on_epoch=True, batch_size=x.size(0))

        f1 = _compute_batch_f1(logits, y_loss)
        self.log(name=phase(constants.Criterion.F1), value=f1, on_step=False, on_epoch=True, batch_size=x.size(0))

        return loss

    def training_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        """Training step."""

        return self._common_step(batch=batch, batch_idx=batch_idx, phase=constants.Phase.TRAINING)

    def validation_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,
    ) -> torch.Tensor:
        """Validation step."""

        return self._common_step(batch=batch, batch_idx=batch_idx, phase=constants.Phase.VALIDATION)

    def test_step(
        self,
        batch: tuple[torch.Tensor, torch.Tensor],
        batch_idx: int,  # pylint: disable=unused-argument
    ) -> torch.Tensor:
        """Test step."""

        x, y = batch
        logits = self.forward(x)
        loss = self._loss_fn(logits, y)
        self.log(name=constants.Phase.TESTING(constants.Criterion.LOSS), value=loss, on_step=True, batch_size=x.size(0))
        acc = self._compute_accuracy(logits, y)
        self.log(
            name=constants.Phase.TESTING(constants.Criterion.ACCURACY),
            value=acc,
            on_step=True,
            batch_size=x.size(0),
        )

        probis = nn.functional.softmax(logits, dim=1)
        self._y_test_true = torch.cat([self._y_test_true.to(y.device), y.long()])
        self._y_test_pred = torch.cat([self._y_test_pred.to(logits.device), probis.float()])

        if self._enable_explainability or self._enable_error_analysis:
            self._x_test_samples.extend(img.detach().cpu() for img in x)

        return loss

    def on_test_epoch_end(self) -> None:
        """Test epoch end: ROC curves, confusion matrix, F1, and optional explainability / error analysis."""

        if self._y_test_pred.numel() == 0:
            return

        y_true_np = self._y_test_true.detach().cpu().numpy()
        y_prob_np = self._y_test_pred.detach().cpu().numpy()

        for i in range(y_prob_np.shape[1]):
            binary_true = (y_true_np == i).astype(int)
            if len(np.unique(binary_true)) < 2:
                continue
            fpr, tpr, _ = roc_curve(y_true=binary_true, y_score=y_prob_np[:, i])
            self.plot_roc_curve(fpr, tpr, i)

        y_pred_cls = y_prob_np.argmax(axis=1)
        macro_f1 = float(f1_score(y_true_np, y_pred_cls, average="macro", zero_division=0))
        self.log(name=constants.Phase.TESTING(constants.Criterion.F1), value=macro_f1)
        self.plot_confusion_matrix(y_true_np, y_pred_cls)

        self._run_post_eval_diagnostics(y_true_np=y_true_np, y_prob_np=y_prob_np)

        self._y_test_true = torch.tensor([], dtype=torch.long)
        self._y_test_pred = torch.tensor([], dtype=torch.float32)
        self._x_test_samples.clear()

    def _run_post_eval_diagnostics(self, y_true_np: np.ndarray, y_prob_np: np.ndarray) -> None:
        """Optionally run Grad-CAM explainability and classification error analysis."""

        if not (self._enable_explainability or self._enable_error_analysis):
            return

        from vision_trains.core.model.explainability import (  # pylint: disable=import-outside-toplevel
            save_classification_error_analysis,
            save_gradcam_grid,
        )

        out_dir = self._eval_output_dir or "."
        tb_writer: Any = self.logger.experiment if self.logger is not None else None

        if self._enable_error_analysis:
            save_classification_error_analysis(
                images=self._x_test_samples,
                y_true=y_true_np,
                y_probs=y_prob_np,
                output_dir=out_dir,
                backbone=str(self._model_config.backbone),
                top_k=self._error_analysis_top_k,
                denorm_fn=self._denorm_fn,
                tb_writer=tb_writer,
                step=self.current_epoch,
            )

        if self._enable_explainability and self._x_test_samples:
            save_gradcam_grid(
                model=self._classifier,
                images=self._x_test_samples[: self._explainability_num_samples],
                y_true=y_true_np[: self._explainability_num_samples],
                y_probs=y_prob_np[: self._explainability_num_samples],
                output_dir=out_dir,
                backbone=str(self._model_config.backbone),
                target_layer_name=self._gradcam_target_layer,
                denorm_fn=self._denorm_fn,
                device=self.device,
                tb_writer=tb_writer,
                step=self.current_epoch,
            )

    def plot_roc_curve(self, fpr: np.ndarray, tpr: np.ndarray, class_index: int) -> None:
        """Plot the ROC curve."""

        plt.figure(figsize=(10, 10))
        plt.plot(fpr, tpr, label=f"{self._model_config.backbone} (AUC = {np.trapezoid(tpr, fpr):.2f})")
        plt.plot([0, 1], [0, 1], color="navy", linestyle="--", label="Random")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve for Class {class_index}")
        plt.legend(loc="lower right")

        if self.logger is not None:
            self.logger.experiment.add_figure(  # type: ignore[union-attr]
                f"ROC Curve Class {class_index} ({self._model_config.backbone})",
                plt.gcf(),
                self.current_epoch,
            )
        plt.close()

    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """Plot the confusion matrix."""

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(10, 10))
        plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)  # type: ignore[attr-defined]
        plt.title(f"Confusion Matrix ({self._model_config.backbone})")
        plt.colorbar()
        tick_marks = np.arange(cm.shape[0])
        plt.yticks(tick_marks, tick_marks)  # type: ignore[arg-type]
        plt.ylabel("True Label")
        plt.xticks(tick_marks, tick_marks)  # type: ignore[arg-type]
        plt.xlabel("Predicted Label")

        thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
        for i, j in np.ndindex(cm.shape):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

        local_logger.info("Confusion Matrix:\n%s", cm)

        if self.logger is not None:
            self.logger.experiment.add_figure(  # type: ignore[union-attr]
                "Confusion Matrix",
                plt.gcf(),
                self.current_epoch,
            )
        plt.close()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""

        return self._classifier(x.to(self.dtype))
