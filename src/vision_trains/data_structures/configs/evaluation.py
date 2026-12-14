import os
from typing import Self

from pydantic import NonNegativeFloat, PositiveInt, field_validator, model_validator

from vision_trains import constants as C
from vision_trains.data_structures.base import BaseDataModel
from vision_trains.data_structures.configs.model import ModelConfig
from vision_trains.data_structures.type_alias import PrecisionType


class EvaluationConfig(BaseDataModel):
    """Evaluation configuration."""

    name: str
    evalset_dir: str
    models: list[ModelConfig]
    device: str = "cuda"
    precision: PrecisionType = C.DEFAULT_PRECISION  # type: ignore[assignment]
    random_seed: PositiveInt = C.DEFAULT_RANDOM_SEED
    score_threshold: NonNegativeFloat = C.DEFAULT_SCORE_THRESHOLD
    iou_threshold: NonNegativeFloat = C.DEFAULT_IOU_THRESHOLD
    enable_explainability: bool = False
    enable_error_analysis: bool = False
    explainability_num_samples: PositiveInt = 8
    error_analysis_top_k: PositiveInt = 16
    gradcam_target_layer: str | None = None

    @field_validator("score_threshold", "iou_threshold")
    @classmethod
    def threshold_is_valid(cls, v: float) -> float:
        """Validate threshold values in [0, 1]."""

        if v < 0 or v > 1:
            raise ValueError("Threshold must be between 0 and 1")
        return v

    @model_validator(mode="after")
    def evalset_dir_is_valid(self) -> Self:
        """Validate the evaluation set directory."""

        if not os.path.isdir(self.evalset_dir):
            raise ValueError(f"evalset_dir {self.evalset_dir} does not exist.")

        return self
