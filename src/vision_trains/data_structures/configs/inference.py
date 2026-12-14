from typing import Self

from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

from vision_trains import constants as C
from vision_trains import registry
from vision_trains.data_structures.base import BaseDataModel
from vision_trains.data_structures.configs.model import ModelConfig
from vision_trains.data_structures.configs.transforms import PreprocessingConfig


def _validate_single_source(v: int | str) -> int | str:
    """Normalize and validate a single camera index, stream URL, video file, or image folder."""

    if isinstance(v, str):
        stripped = v.strip()
        if not stripped:
            raise ValueError("source must be a non-empty camera index, URL, or file/directory path.")
        if stripped.isdigit():
            return int(stripped)
        return stripped

    if v < 0:
        raise ValueError("Camera index source must be a non-negative integer.")
    return v


class InferenceConfig(BaseDataModel):
    """Real-time single-stage or two-stage deployment configuration with single or multi-source support."""

    detector: ModelConfig | None = None
    classifier: ModelConfig | None = None
    detector_preprocessing: PreprocessingConfig | None = None
    classifier_preprocessing: PreprocessingConfig | None = None
    source: int | str = 0
    sources: list[int | str] | None = None
    loop_media: bool = False
    device: str = "auto"
    score_threshold: NonNegativeFloat = C.DEFAULT_SCORE_THRESHOLD
    detector_labels: dict[int, str] | None = None
    classifier_labels: dict[int, str] | None = None
    active_filters: list[C.FilterType | str] = Field(default_factory=list)
    apply_filters_to_model: bool = False
    show_overlays: bool = True
    show_hud: bool = True
    window_name: str = C.DEFAULT_WINDOW_NAME
    host: str = C.DEFAULT_SERVER_HOST
    port: PositiveInt = C.DEFAULT_SERVER_PORT
    max_fps: PositiveFloat | None = None
    headless: bool = False
    stream_to_browser: bool = False
    jpeg_quality: PositiveInt = 80
    enable_query_endpoints: bool = False
    tracker_iou_threshold: NonNegativeFloat = C.DEFAULT_TRACKER_IOU_THRESHOLD
    tracker_max_missed_frames: NonNegativeInt = C.DEFAULT_TRACKER_MAX_MISSED_FRAMES

    @property
    def deployment_mode(self) -> str:
        """Return ``'two_stage'``, ``'detector_only'``, or ``'classifier_only'``."""

        if self.detector is not None and self.classifier is not None:
            return "two_stage"
        if self.detector is not None:
            return "detector_only"
        return "classifier_only"

    @property
    def resolved_sources(self) -> list[int | str]:
        """Return the ordered list of configured video/media sources."""

        if self.sources is not None:
            return list(self.sources)
        return [self.source]

    @field_validator("source")
    @classmethod
    def source_is_valid(cls, v: int | str) -> int | str:
        """Validate camera index, stream URL, video path, or image folder."""

        return _validate_single_source(v)

    @field_validator("sources")
    @classmethod
    def sources_are_valid(cls, v: list[int | str] | None) -> list[int | str] | None:
        """Validate optional list of multiple video/media sources."""

        if v is None:
            return None
        if not v:
            raise ValueError("sources must contain at least one video source when provided.")
        return [_validate_single_source(item) for item in v]

    @field_validator("active_filters")
    @classmethod
    def filters_are_valid(cls, v: list[C.FilterType | str]) -> list[C.FilterType | str]:
        """Validate built-in or custom-registered frame filters."""

        validated: list[C.FilterType | str] = []
        for item in v:
            if isinstance(item, C.FilterType) or registry.get_custom_filter(str(item)) is not None:
                validated.append(item)
            elif registry.is_registered_filter(item):
                validated.append(C.FilterType(item))
            else:
                raise ValueError(
                    f"Unknown frame filter '{item}'. Use a built-in FilterType or register one via "
                    "vision_trains.register_filter()."
                )
        return validated

    @field_validator("score_threshold", "tracker_iou_threshold")
    @classmethod
    def score_threshold_is_valid(cls, v: float) -> float:
        """Validate confidence and tracker IoU thresholds."""

        if v < 0 or v > 1:
            raise ValueError("Threshold must be between 0 and 1.")
        return v

    @field_validator("port")
    @classmethod
    def port_is_valid(cls, v: int) -> int:
        """Validate server port number."""

        if v > 65535:
            raise ValueError("port must be between 1 and 65535.")
        return v

    @field_validator("jpeg_quality")
    @classmethod
    def jpeg_quality_is_valid(cls, v: int) -> int:
        """Validate MJPEG encoding quality in [1, 100]."""

        if v > 100:
            raise ValueError("jpeg_quality must be between 1 and 100.")
        return v

    @model_validator(mode="after")
    def validate_models_for_inference(self) -> Self:
        """Ensure at least one model is configured with matching preprocessing and backbone type."""

        if self.detector is None and self.classifier is None:
            raise ValueError("At least one of 'detector' or 'classifier' must be configured for inference.")

        if self.detector is not None:
            if not registry.is_detector_backbone(self.detector.backbone):
                raise ValueError(f"detector backbone '{self.detector.backbone}' is not a detection model.")
            if self.detector_preprocessing is None:
                raise ValueError("detector_preprocessing is required when detector is configured.")

        if self.classifier is not None:
            if not registry.is_classifier_backbone(self.classifier.backbone):
                raise ValueError(f"classifier backbone '{self.classifier.backbone}' is not a classification model.")
            if self.classifier_preprocessing is None:
                raise ValueError("classifier_preprocessing is required when classifier is configured.")

        return self
