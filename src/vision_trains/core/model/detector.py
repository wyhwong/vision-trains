from typing import Any, Iterator

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch import nn

import vision_trains.core.model.utils
from vision_trains import constants
from vision_trains.core.model.base import BaseVisionLightningModule
from vision_trains.core.model.metrics import DetectionMetricsResult, evaluate_detections
from vision_trains.data_structures import DetectionBatch
from vision_trains.data_structures import configs as config
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def _draw_detection_sample(
    image: torch.Tensor,
    target: dict[str, torch.Tensor] | None = None,
    prediction: dict[str, torch.Tensor] | None = None,
    score_threshold: float = 0.5,
) -> torch.Tensor:
    """Render ground-truth (green) and predicted (red) bounding boxes on a CHW image tensor."""

    img_uint8 = (image.detach().cpu().clamp(0.0, 1.0) * 255).to(torch.uint8)

    if target is not None and target["boxes"].numel() > 0:
        gt_boxes = target["boxes"].detach().cpu()
        gt_labels = [f"GT:{int(lbl)}" for lbl in target["labels"].detach().cpu().tolist()]
        img_uint8 = torchvision.utils.draw_bounding_boxes(img_uint8, boxes=gt_boxes, labels=gt_labels, colors="green")

    if prediction is not None and prediction["boxes"].numel() > 0:
        scores = prediction["scores"].detach().cpu()
        keep = scores >= score_threshold
        if keep.any():
            pred_boxes = prediction["boxes"].detach().cpu()[keep]
            pred_labels = [
                f"P:{int(lbl)} ({score:.2f})"
                for lbl, score in zip(
                    prediction["labels"].detach().cpu()[keep].tolist(),
                    scores[keep].tolist(),
                )
            ]
            img_uint8 = torchvision.utils.draw_bounding_boxes(
                img_uint8,
                boxes=pred_boxes,
                labels=pred_labels,
                colors="red",
            )

    return img_uint8.float() / 255.0


class DetectorModel(BaseVisionLightningModule):
    """LightningModule wrapper for TorchVision object detection models."""

    def __init__(
        self,
        model_config: config.ModelConfig,
        score_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        eval_output_dir: str | None = None,
        enable_error_analysis: bool = False,
        error_analysis_top_k: int = 8,
    ) -> None:
        """Initialize the DetectorModel object.

        Args:
            model_config (config.ModelConfig): The model configuration.
            score_threshold (float): Confidence score threshold for visualization.
            iou_threshold (float): IoU threshold for per-class AP and PR curves.
            image_mean (list[float] | None): Per-channel mean for internal detector normalization.
            image_std (list[float] | None): Per-channel std for internal detector normalization.
            eval_output_dir (str | None): Optional directory for saving error analysis reports.
            enable_error_analysis (bool): Whether to generate FP/FN error analysis artifacts on test.
            error_analysis_top_k (int): Maximum worst error frames to include in the gallery.
        """

        super().__init__()

        local_logger.info("Initializing DetectorModel with config: %s", model_config)

        self._model_config = model_config
        self._score_threshold = score_threshold
        self._iou_threshold = iou_threshold
        self._eval_output_dir = eval_output_dir
        self._enable_error_analysis = bool(enable_error_analysis)
        self._error_analysis_top_k = int(error_analysis_top_k)
        self._detector = vision_trains.core.model.utils.initialize_detector(
            model_config=self._model_config,
            image_mean=image_mean,
            image_std=image_std,
        )

        self._val_predictions: list[dict[str, torch.Tensor]] = []
        self._val_targets: list[dict[str, torch.Tensor]] = []
        self._test_predictions: list[dict[str, torch.Tensor]] = []
        self._test_targets: list[dict[str, torch.Tensor]] = []
        self._test_images: list[torch.Tensor] = []

    def _trainable_parameters(self) -> Iterator[Any]:
        """Return trainable parameters of the underlying detector."""

        return self._detector.parameters()

    def _prepare_batch(self, batch: DetectionBatch) -> DetectionBatch:
        """Move image tensors and target dicts to the module dtype."""

        images, targets = batch
        cast_images = [img.to(dtype=self.dtype) for img in images]
        cast_targets = [
            {k: (v.to(dtype=self.dtype) if k == "boxes" else v) for k, v in target.items()} for target in targets
        ]
        return cast_images, cast_targets

    def _compute_eval_loss(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Compute validation loss without mutating BatchNorm running statistics."""

        was_training = self._detector.training
        self._detector.train()
        for module in self._detector.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                module.eval()

        try:
            with torch.no_grad():
                loss_dict: dict[str, torch.Tensor] = self._detector(images, targets)
                total_loss = sum(loss_dict.values(), torch.tensor(0.0, device=self.device, dtype=self.dtype))
        finally:
            self._detector.train(was_training)

        return total_loss

    def _log_sample_detections(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
        phase: constants.Phase,
        predictions: list[dict[str, torch.Tensor]] | None = None,
    ) -> None:
        """Log sample images with bounding boxes to TensorBoard."""

        if self.logger is None or not images:
            return

        rendered = [
            _draw_detection_sample(
                image=img,
                target=tgt,
                prediction=predictions[idx] if predictions is not None else None,
                score_threshold=self._score_threshold,
            )
            for idx, (img, tgt) in enumerate(zip(images[:4], targets[:4]))
        ]
        grid = torchvision.utils.make_grid(rendered)
        self.logger.experiment.add_image(  # type: ignore[union-attr]
            f"sample_detections_{phase}",
            grid,
            self.current_epoch,
        )

    def training_step(self, batch: DetectionBatch, batch_idx: int) -> torch.Tensor:
        """Training step."""

        images, targets = self._prepare_batch(batch)
        if batch_idx == 0:
            self._log_sample_detections(images=images, targets=targets, phase=constants.Phase.TRAINING)

        loss_dict: dict[str, torch.Tensor] = self._detector(images, targets)
        total_loss = sum(loss_dict.values(), torch.tensor(0.0, device=self.device, dtype=self.dtype))

        batch_size = len(images)
        self.log(
            name=constants.Phase.TRAINING(constants.Criterion.LOSS),
            value=total_loss,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        for loss_name, loss_value in loss_dict.items():
            self.log(name=constants.Phase.TRAINING(loss_name), value=loss_value, on_step=True, batch_size=batch_size)

        return total_loss

    def validation_step(self, batch: DetectionBatch, batch_idx: int) -> torch.Tensor:
        """Validation step computing both validation loss and detection predictions."""

        images, targets = self._prepare_batch(batch)
        val_loss = self._compute_eval_loss(images, targets)

        self._detector.eval()
        predictions: list[dict[str, torch.Tensor]] = self._detector(images)

        if batch_idx == 0:
            self._log_sample_detections(
                images=images,
                targets=targets,
                predictions=predictions,
                phase=constants.Phase.VALIDATION,
            )

        self._val_predictions.extend({k: v.detach().cpu() for k, v in p.items()} for p in predictions)
        self._val_targets.extend({k: v.detach().cpu() for k, v in t.items()} for t in targets)

        self.log(
            name=constants.Phase.VALIDATION(constants.Criterion.LOSS),
            value=val_loss,
            on_step=False,
            on_epoch=True,
            batch_size=len(images),
        )
        return val_loss

    def on_validation_epoch_end(self) -> None:
        """Compute and log validation mAP metrics at the end of each validation epoch."""

        if not self._val_targets:
            return

        metrics = evaluate_detections(
            predictions=self._val_predictions,
            targets=self._val_targets,
            num_classes=self._model_config.num_classes,
            iou_threshold=self._iou_threshold,
        )
        self.log(name=constants.Phase.VALIDATION(constants.Criterion.MAP), value=metrics.map_score, on_epoch=True)
        self.log(name=constants.Phase.VALIDATION("map_50"), value=metrics.map_50, on_epoch=True)
        self.log(name=constants.Phase.VALIDATION("map_75"), value=metrics.map_75, on_epoch=True)

        self._val_predictions.clear()
        self._val_targets.clear()

    def test_step(self, batch: DetectionBatch, batch_idx: int) -> None:
        """Test step running inference and accumulating predictions."""

        images, targets = self._prepare_batch(batch)
        predictions: list[dict[str, torch.Tensor]] = self._detector(images)

        if batch_idx == 0:
            self._log_sample_detections(
                images=images,
                targets=targets,
                predictions=predictions,
                phase=constants.Phase.TESTING,
            )

        self._test_predictions.extend({k: v.detach().cpu() for k, v in p.items()} for p in predictions)
        self._test_targets.extend({k: v.detach().cpu() for k, v in t.items()} for t in targets)
        if self._enable_error_analysis:
            self._test_images.extend(img.detach().cpu() for img in images)

    def on_test_epoch_end(self) -> None:
        """Compute, log, and plot detection metrics at the end of evaluation."""

        if not self._test_targets:
            return

        metrics = evaluate_detections(
            predictions=self._test_predictions,
            targets=self._test_targets,
            num_classes=self._model_config.num_classes,
            iou_threshold=self._iou_threshold,
        )
        self._log_test_metrics(metrics)

        for class_id, (recalls, precisions) in metrics.pr_curves.items():
            self.plot_pr_curve(recalls, precisions, class_id, metrics.per_class_ap[class_id])

        if self._enable_error_analysis:
            from vision_trains.core.model.explainability import (  # pylint: disable=import-outside-toplevel
                save_detection_error_analysis,
            )

            tb_writer: Any = self.logger.experiment if self.logger is not None else None
            save_detection_error_analysis(
                images=self._test_images,
                predictions=self._test_predictions,
                targets=self._test_targets,
                output_dir=self._eval_output_dir or ".",
                backbone=str(self._model_config.backbone),
                score_threshold=self._score_threshold,
                iou_threshold=self._iou_threshold,
                top_k=self._error_analysis_top_k,
                tb_writer=tb_writer,
                step=self.current_epoch,
            )

        self._test_predictions.clear()
        self._test_targets.clear()
        self._test_images.clear()

    def _log_test_metrics(self, metrics: DetectionMetricsResult) -> None:
        """Log aggregated detection evaluation metrics."""

        self.log(name=constants.Phase.TESTING(constants.Criterion.MAP), value=metrics.map_score)
        self.log(name=constants.Phase.TESTING("map_50"), value=metrics.map_50)
        self.log(name=constants.Phase.TESTING("map_75"), value=metrics.map_75)
        self.log(name=constants.Phase.TESTING("precision"), value=metrics.precision)
        self.log(name=constants.Phase.TESTING("recall"), value=metrics.recall)

        local_logger.info(
            "Detection Evaluation (%s): mAP=%.4f, mAP@50=%.4f, mAP@75=%.4f, Precision=%.4f, Recall=%.4f",
            self._model_config.backbone,
            metrics.map_score,
            metrics.map_50,
            metrics.map_75,
            metrics.precision,
            metrics.recall,
        )

    def plot_pr_curve(
        self,
        recalls: np.ndarray,
        precisions: np.ndarray,
        class_id: int,
        ap: float,
    ) -> None:
        """Plot the Precision-Recall curve for a foreground class and log to TensorBoard."""

        plt.figure(figsize=(10, 10))
        if recalls.size > 0 and precisions.size > 0:
            plt.plot(recalls, precisions, label=f"{self._model_config.backbone} (AP = {ap:.2f})")
        else:
            plt.plot([0.0, 1.0], [0.0, 0.0], label=f"{self._model_config.backbone} (AP = 0.00)")
        plt.xlim(0.0, 1.0)
        plt.ylim(0.0, 1.05)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"Precision-Recall Curve for Class {class_id}")
        plt.legend(loc="lower left")

        if self.logger is not None:
            self.logger.experiment.add_figure(  # type: ignore[union-attr]
                f"PR Curve Class {class_id} ({self._model_config.backbone})",
                plt.gcf(),
                self.current_epoch,
            )
        plt.close()

    def forward(self, x: torch.Tensor | list[torch.Tensor]) -> Any:
        """Forward pass supporting either a list of CHW tensors or a batched BCHW tensor."""

        if isinstance(x, torch.Tensor):
            images = list(x.to(self.dtype).unbind(0)) if x.ndim == 4 else [x.to(self.dtype)]
        else:
            images = [img.to(self.dtype) for img in x]

        return self._detector(images)
