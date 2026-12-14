import datetime
from typing import Any, Callable

import lightning as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from vision_trains import constants, registry
from vision_trains.core.model.classifier import ClassifierModel
from vision_trains.core.model.detector import DetectorModel
from vision_trains.data_structures import configs as config
from vision_trains.utils import file, logger

local_logger = logger.get_logger(__name__)


class ModelFacade:
    """Class to handle model training, evaluation, and ONNX export."""

    def __init__(
        self,
        denorm_fn: Callable | None = None,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
    ) -> None:
        """Initialize the ModelFacade object.

        Args:
            denorm_fn (Callable | None, optional): The denormalization function for classifiers. Defaults to None.
            image_mean (list[float] | None, optional): Channel mean for detector normalization. Defaults to None.
            image_std (list[float] | None, optional): Channel std for detector normalization. Defaults to None.
        """

        self._denorm_fn = denorm_fn
        self._image_mean = image_mean
        self._image_std = image_std

        local_logger.info("Initializing ModelFacade.")

    @staticmethod
    def _build_model(
        model_config: config.ModelConfig,
        denorm_fn: Callable | None = None,
        score_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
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
    ) -> ClassifierModel | DetectorModel:
        """Instantiate or load from checkpoint the appropriate LightningModule."""

        if registry.is_detector_backbone(model_config.backbone):
            det_kwargs: dict[str, Any] = {
                "model_config": model_config,
                "score_threshold": score_threshold,
                "iou_threshold": iou_threshold,
                "image_mean": image_mean,
                "image_std": image_std,
                "eval_output_dir": eval_output_dir,
                "enable_error_analysis": enable_error_analysis,
                "error_analysis_top_k": error_analysis_top_k,
            }
            if model_config.checkpoint_path:
                return DetectorModel.load_from_checkpoint(  # pylint: disable=E1120
                    checkpoint_path=model_config.checkpoint_path,
                    **det_kwargs,
                )
            return DetectorModel(**det_kwargs)

        cls_kwargs: dict[str, Any] = {
            "model_config": model_config,
            "denorm_fn": denorm_fn,
            "loss_type": loss_type,
            "label_smoothing": label_smoothing,
            "focal_gamma": focal_gamma,
            "class_weights": class_weights,
            "mixup_alpha": mixup_alpha,
            "cutmix_alpha": cutmix_alpha,
            "eval_output_dir": eval_output_dir,
            "enable_explainability": enable_explainability,
            "enable_error_analysis": enable_error_analysis,
            "explainability_num_samples": explainability_num_samples,
            "error_analysis_top_k": error_analysis_top_k,
            "gradcam_target_layer": gradcam_target_layer,
        }
        if model_config.checkpoint_path:
            return ClassifierModel.load_from_checkpoint(  # pylint: disable=E1120
                checkpoint_path=model_config.checkpoint_path,
                **cls_kwargs,
            )
        return ClassifierModel(**cls_kwargs)

    @staticmethod
    def _resolve_weights(
        weight_cfg: list[float] | str | None,
        datamodule: pl.LightningDataModule,
        method_name: str,
    ) -> list[float] | None:
        """Resolve explicit weight list or ``'auto'`` via the datamodule."""

        if weight_cfg is None:
            return None
        if weight_cfg == "auto":
            resolver = getattr(datamodule, method_name, None)
            if resolver is None:
                raise ValueError(f"Datamodule does not support automatic weight calculation ({method_name}).")
            computed: list[float] = resolver()
            local_logger.info("Computed automatic %s: %s", method_name, computed)
            return computed
        return list(weight_cfg)

    def train(
        self,
        model_config: config.ModelConfig,
        training_config: config.TrainingConfig,
        datamodule: pl.LightningDataModule,
        output_dir: str,
        input_sample: torch.Tensor | None = None,
    ) -> None:
        """Train the model."""

        local_logger.info("Training with config: %s", training_config)
        local_logger.info("Model config: %s", model_config)

        resolved_class_weights = self._resolve_weights(
            training_config.class_weights, datamodule, "compute_class_weights"
        )

        model = self._build_model(
            model_config=model_config,
            denorm_fn=self._denorm_fn,
            score_threshold=training_config.score_threshold,
            iou_threshold=training_config.iou_threshold,
            image_mean=self._image_mean,
            image_std=self._image_std,
            loss_type=training_config.loss_type,
            label_smoothing=training_config.label_smoothing,
            focal_gamma=training_config.focal_gamma,
            class_weights=resolved_class_weights,
            mixup_alpha=training_config.mixup_alpha,
            cutmix_alpha=training_config.cutmix_alpha,
        )

        pl.seed_everything(training_config.random_seed)

        model.training_setup(
            num_epochs=training_config.num_epochs,
            optimizer_config=training_config.optimizer,
            scheduler_config=training_config.scheduler,
            input_sample=input_sample,
        )
        mode = "min" if training_config.criterion is constants.Criterion.LOSS else "max"
        max_time = datetime.timedelta(hours=training_config.max_num_hrs) if training_config.max_num_hrs else None
        name = f"train-{training_config.name}"
        version = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root_dir = f"{output_dir}/{name}/{version}"

        local_logger.info("Training results will be logged at %s", root_dir)

        trainer_logger = TensorBoardLogger(save_dir=output_dir, version=version, name=name, log_graph=False)
        trainer = pl.Trainer(
            logger=trainer_logger,
            precision=training_config.precision,
            accelerator=training_config.device,
            max_epochs=training_config.num_epochs,
            max_time=max_time,
            check_val_every_n_epoch=training_config.validate_every,
            log_every_n_steps=1,
            default_root_dir=root_dir,
            callbacks=[
                LearningRateMonitor(
                    logging_interval="step",
                    log_momentum=True,
                    log_weight_decay=True,
                ),
                EarlyStopping(
                    monitor=constants.Phase.VALIDATION(training_config.criterion),
                    patience=training_config.patience,
                    verbose=True,
                    mode=mode,
                ),
                ModelCheckpoint(
                    monitor=constants.Phase.VALIDATION(training_config.criterion),
                    dirpath=root_dir,
                    filename="best",
                    save_top_k=1,
                    save_last=True,
                    verbose=True,
                    mode=mode,
                ),
                ModelCheckpoint(
                    dirpath=root_dir,
                    filename=training_config.name + "-{epoch:02d}",
                    every_n_epochs=training_config.save_every,
                    save_top_k=-1,
                    verbose=True,
                ),
            ],
        )

        trainer.fit(model=model, datamodule=datamodule)
        file.save_as_yml(f"{root_dir}/training.yml", training_config.model_dump(mode="json"))

        if training_config.export_best_as_onnx:
            self._export_checkpoint_as_onnx(model_config, "best.ckpt", root_dir, input_sample)

        if training_config.export_last_as_onnx:
            self._export_checkpoint_as_onnx(model_config, "last.ckpt", root_dir, input_sample)

    def _export_checkpoint_as_onnx(
        self,
        model_config: config.ModelConfig,
        checkpoint_name: str,
        root_dir: str,
        input_sample: torch.Tensor | None = None,
    ) -> None:
        """Export a training checkpoint as ONNX via ``ModelExporter``."""

        from vision_trains.core.model.exporter import ModelExporter  # pylint: disable=import-outside-toplevel

        local_logger.info("Exporting checkpoint %s as ONNX", checkpoint_name)
        checkpoint_path = f"{root_dir}/{checkpoint_name}"
        onnx_name = checkpoint_name.replace(".ckpt", ".onnx")
        onnx_path = f"{root_dir}/{onnx_name}"
        height = int(input_sample.shape[-2]) if input_sample is not None else 224
        width = int(input_sample.shape[-1]) if input_sample is not None else 224

        export_cfg = config.ExportConfig(
            model=model_config.model_copy(update={"checkpoint_path": checkpoint_path}),
            output_path=onnx_path,
            export_format=constants.ExportFormat.ONNX,
            input_height=height,
            input_width=width,
            image_mean=self._image_mean,
            image_std=self._image_std,
        )
        ModelExporter.export(export_config=export_cfg)

    @staticmethod
    def evaluate(
        evaluation_config: config.EvaluationConfig,
        dataloader: torch.utils.data.DataLoader,
        output_dir: str,
        image_mean: list[float] | None = None,
        image_std: list[float] | None = None,
        denorm_fn: Callable | None = None,
    ) -> None:
        """Evaluate trained models with optional Grad-CAM explainability and error analysis."""

        local_logger.info("Evaluating with config %s", evaluation_config)

        pl.seed_everything(evaluation_config.random_seed)

        name = f"eval-{evaluation_config.name}"
        version = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root_dir = f"{output_dir}/{name}/{version}"

        local_logger.info("Evaluation results will be logged at %s", root_dir)

        trainer_logger = TensorBoardLogger(save_dir=output_dir, version=version, name=name)
        trainer = pl.Trainer(
            logger=trainer_logger,
            precision=evaluation_config.precision,
            accelerator=evaluation_config.device,
            default_root_dir=root_dir,
        )
        for model_config in evaluation_config.models:
            model = ModelFacade._build_model(
                model_config=model_config,
                denorm_fn=denorm_fn,
                score_threshold=evaluation_config.score_threshold,
                iou_threshold=evaluation_config.iou_threshold,
                image_mean=image_mean,
                image_std=image_std,
                eval_output_dir=root_dir,
                enable_explainability=evaluation_config.enable_explainability,
                enable_error_analysis=evaluation_config.enable_error_analysis,
                explainability_num_samples=evaluation_config.explainability_num_samples,
                error_analysis_top_k=evaluation_config.error_analysis_top_k,
                gradcam_target_layer=evaluation_config.gradcam_target_layer,
            )
            trainer.test(model=model, dataloaders=dataloader)

        file.save_as_yml(f"{root_dir}/evaluation.yml", evaluation_config.model_dump(mode="json"))
