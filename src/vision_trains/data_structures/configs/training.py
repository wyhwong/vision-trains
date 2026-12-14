import os
from typing import Literal, Self

from pydantic import NonNegativeFloat, PositiveInt, field_validator, model_validator

from vision_trains import constants as C
from vision_trains.data_structures.base import BaseDataModel
from vision_trains.data_structures.configs.optimization import OptimizerConfig, SchedulerConfig
from vision_trains.data_structures.type_alias import PrecisionType


class TrainingConfig(BaseDataModel):
    """Training configuration."""

    name: str
    num_epochs: PositiveInt
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    trainset_dir: str
    valset_dir: str
    testset_dir: str | None = None
    device: str = "cuda"
    max_num_hrs: NonNegativeFloat | None = None
    criterion: C.Criterion = C.Criterion.LOSS
    validate_every: PositiveInt = C.DEFAULT_VALIDATE_EVERY
    save_every: PositiveInt = C.DEFAULT_SAVE_EVERY
    patience: PositiveInt = C.DEFAULT_PATIENCE
    random_seed: PositiveInt = C.DEFAULT_RANDOM_SEED
    precision: PrecisionType = C.DEFAULT_PRECISION  # type: ignore[assignment]
    export_last_as_onnx: bool = False
    export_best_as_onnx: bool = False
    score_threshold: NonNegativeFloat = C.DEFAULT_SCORE_THRESHOLD
    iou_threshold: NonNegativeFloat = C.DEFAULT_IOU_THRESHOLD
    # Imbalanced classification & regularization options
    loss_type: C.LossType | None = None
    label_smoothing: NonNegativeFloat = 0.0
    focal_gamma: NonNegativeFloat = 2.0
    class_weights: list[float] | Literal["auto"] | None = None
    mixup_alpha: NonNegativeFloat = 0.0
    cutmix_alpha: NonNegativeFloat = 0.0

    @field_validator("score_threshold", "iou_threshold")
    @classmethod
    def threshold_is_valid(cls, v: float) -> float:
        """Validate threshold values in [0, 1]."""

        if v < 0 or v > 1:
            raise ValueError("Threshold must be between 0 and 1")
        return v

    @field_validator("label_smoothing")
    @classmethod
    def label_smoothing_is_valid(cls, v: float) -> float:
        """Validate label smoothing in [0, 1)."""

        if v < 0 or v >= 1:
            raise ValueError("label_smoothing must be in [0, 1).")
        return v

    @field_validator("class_weights")
    @classmethod
    def weights_are_valid(cls, v: list[float] | str | None) -> list[float] | str | None:
        """Validate positive class weight lists or 'auto'."""

        if isinstance(v, list):
            if not v or any(w <= 0 for w in v):
                raise ValueError("Class weights must be a non-empty list of positive floats.")
        return v

    @model_validator(mode="after")
    def trainset_dir_is_valid(self) -> Self:
        """Validate the training set directory."""

        if not os.path.isdir(self.trainset_dir):
            raise ValueError(f"trainset_dir {self.trainset_dir} does not exist.")

        return self

    @model_validator(mode="after")
    def valset_dir_is_valid(self) -> Self:
        """Validate the validation set directory."""

        if not os.path.isdir(self.valset_dir):
            raise ValueError(f"valset_dir {self.valset_dir} does not exist.")

        return self

    @model_validator(mode="after")
    def testset_dir_is_valid(self) -> Self:
        """Validate the test set directory."""

        if self.testset_dir and not os.path.isdir(self.testset_dir):
            raise ValueError(f"testset_dir {self.testset_dir} does not exist.")

        return self
