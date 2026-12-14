from typing import Self

from pydantic import ValidationInfo, field_validator, model_validator

from vision_trains import constants, registry
from vision_trains.data_structures.base import BaseDataModel
from vision_trains.data_structures.configs.dataloader import DataloaderConfig
from vision_trains.data_structures.configs.evaluation import EvaluationConfig
from vision_trains.data_structures.configs.model import ModelConfig
from vision_trains.data_structures.configs.training import TrainingConfig
from vision_trains.data_structures.configs.transforms import PreprocessingConfig
from vision_trains.utils.logger import get_logger

local_logger = get_logger(__name__)


class PipelineConfig(BaseDataModel):
    """End-to-end training & evaluation pipeline configuration."""

    task: constants.TaskType = constants.TaskType.CLASSIFICATION
    enable_training: bool
    enable_evaluation: bool
    preprocessing: PreprocessingConfig
    dataloader: DataloaderConfig
    model: ModelConfig | None = None
    training: TrainingConfig | None = None
    evaluation: EvaluationConfig | None = None

    @field_validator("training")
    @classmethod
    def training_is_required_if_enable_training(
        cls, v: TrainingConfig | None, info: ValidationInfo
    ) -> TrainingConfig | None:
        """Ensure training is required if enabled."""

        if info.data.get("enable_training") and not v:
            raise ValueError("Training config is required if enable training")

        if not info.data.get("enable_training"):
            if v:
                local_logger.warning("Training config is provided but ignored because training is disabled.")
            return None

        return v

    @field_validator("model")
    @classmethod
    def model_is_required_if_enable_training(cls, v: ModelConfig | None, info: ValidationInfo) -> ModelConfig | None:
        """Ensure model config is required if training is enabled."""

        if info.data.get("enable_training") and not v:
            raise ValueError("Model config is required if enable training")

        if not info.data.get("enable_training"):
            if v:
                local_logger.warning("Model config is provided but ignored because training is disabled.")
            return None

        return v

    @field_validator("evaluation")
    @classmethod
    def evaluation_is_required_if_enable_evaluation(
        cls, v: EvaluationConfig | None, info: ValidationInfo
    ) -> EvaluationConfig | None:
        """Ensure evaluation is required if enabled."""

        if info.data.get("enable_evaluation") and not v:
            raise ValueError("evaluation is required if enabled")

        if not info.data.get("enable_evaluation"):
            return None

        return v

    @model_validator(mode="after")
    def consistent_random_seed_in_training_and_evaluation(self) -> Self:
        """Ensure the random seed is consistent in training and evaluation."""

        if not (self.enable_training and self.enable_evaluation):
            return self

        if self.training is not None and self.evaluation is not None:
            if self.training.random_seed != self.evaluation.random_seed:
                raise ValueError("Random seed in training and evaluation must be the same")

        return self

    @model_validator(mode="after")
    def validate_task_consistency(self) -> Self:
        """Ensure model backbones and training criterion match the selected task."""

        self._validate_backbone_for_task(self.model)
        if self.evaluation is not None:
            for model_cfg in self.evaluation.models:
                self._validate_backbone_for_task(model_cfg)

        if self.training is not None:
            if self.task is constants.TaskType.CLASSIFICATION and self.training.criterion is constants.Criterion.MAP:
                raise ValueError("Criterion 'map' is only supported for detection tasks.")
            if self.task is constants.TaskType.DETECTION and self.training.criterion in (
                constants.Criterion.ACCURACY,
                constants.Criterion.F1,
            ):
                raise ValueError(f"Criterion '{self.training.criterion}' is only supported for classification tasks.")

        return self

    @model_validator(mode="after")
    def validate_ignore_dataset_mapping(self) -> Self:
        """Ensure ignore_dataset_mapping is used only with single-class ('object') detection models."""

        if not self.dataloader.ignore_dataset_mapping:
            return self
        if self.task is not constants.TaskType.DETECTION:
            raise ValueError("dataloader.ignore_dataset_mapping is only supported for detection tasks.")

        models_to_check: list[ModelConfig] = []
        if self.model is not None:
            models_to_check.append(self.model)
        if self.evaluation is not None:
            models_to_check.extend(self.evaluation.models)

        if any(m.num_classes != 1 for m in models_to_check):
            raise ValueError(
                "When dataloader.ignore_dataset_mapping is True, model.num_classes must be 1 (single 'object' class)."
            )
        return self

    def _validate_backbone_for_task(self, model_cfg: ModelConfig | None) -> None:
        """Validate a single model backbone against the pipeline task."""

        if model_cfg is None:
            return
        if self.task is constants.TaskType.CLASSIFICATION and not registry.is_classifier_backbone(model_cfg.backbone):
            raise ValueError(f"Backbone '{model_cfg.backbone}' is not a classification model.")
        if self.task is constants.TaskType.DETECTION and not registry.is_detector_backbone(model_cfg.backbone):
            raise ValueError(f"Backbone '{model_cfg.backbone}' is not a detection model.")
