from datetime import datetime, timezone
from typing import Any

import numpy as np
from pydantic import Field

from vision_trains import constants
from vision_trains.data_structures.base import BaseDataModel, BaseRuntimeModel


class TrackedDetectionSchema(BaseDataModel):
    """Schema for a single tracked object's detection, classification, and existence duration."""

    track_id: int = Field(description="Persistent tracker identifier assigned across consecutive frames.")
    bbox: list[int] = Field(description="Bounding box coordinates [x1, y1, x2, y2] in original frame pixels.")
    label: str | None = Field(
        default=None,
        description="Final resolved class label (from classifier when provided, otherwise from detector).",
    )
    score: float | None = Field(
        default=None,
        description="Final resolved confidence score in [0, 1] matching the final label.",
    )
    det_class_id: int | None = Field(default=None, description="1-indexed detector class identifier.")
    det_label: str | None = Field(default=None, description="Human-readable detector class name.")
    det_score: float | None = Field(default=None, description="Detector confidence score in [0, 1].")
    cls_class_id: int | None = Field(default=None, description="0-indexed classifier class identifier.")
    cls_label: str | None = Field(default=None, description="Human-readable classifier class name.")
    cls_score: float | None = Field(default=None, description="Classifier confidence score in [0, 1].")
    first_seen_at: datetime = Field(description="UTC timestamp when this tracked object was first detected.")
    last_seen_at: datetime = Field(description="UTC timestamp when this tracked object was most recently seen.")
    duration_seconds: float = Field(description="Elapsed duration of existence in seconds since first seen.")
    frames_seen: int = Field(description="Total number of frames in which this tracked object was matched.")


class InferenceQueryResponse(BaseDataModel):
    """Response payload for live detection & classification query endpoints."""

    camera_source: int | str = Field(description="Active camera index, stream URL, video path, or image folder.")
    timestamp: datetime = Field(description="UTC timestamp of this inference snapshot.")
    latency_ms: float = Field(description="End-to-end inference + tracking latency in milliseconds.")
    num_detections: int = Field(description="Total number of active detections returned.")
    results: list[TrackedDetectionSchema] = Field(
        default_factory=list,
        description="Current tracked detection and classification results.",
    )


class MultiSourceQueryResponse(BaseDataModel):
    """Response payload aggregating live inference snapshots across all active sources."""

    timestamp: datetime = Field(description="UTC timestamp when the multi-source snapshot was compiled.")
    num_sources: int = Field(description="Total number of active media sources.")
    sources: dict[str, InferenceQueryResponse] = Field(
        default_factory=dict,
        description="Per-source inference snapshots keyed by source identifier.",
    )


class SettingsUpdateRequest(BaseDataModel):
    """Payload for live updates to deployment filters and thresholds."""

    active_filters: list[constants.FilterType | str] | None = None
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    apply_filters_to_model: bool | None = None
    show_overlays: bool | None = None


class SourceUpdateRequest(BaseDataModel):
    """Payload for switching camera index or stream URL at runtime."""

    source: int | str


class DetectionClassificationItem(BaseDataModel):
    """A single tracked item paired with its detection, classification, and existence duration."""

    bbox: list[int]
    det_class_id: int | None = None
    det_label: str | None = None
    det_score: float | None = None
    cls_class_id: int | None = None
    cls_label: str | None = None
    cls_score: float | None = None
    track_id: int = 0
    first_seen_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_seen_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    duration_seconds: float = 0.0
    frames_seen: int = 1

    @property
    def label(self) -> str | None:
        """Final resolved class label: classifier overrides detector when provided."""

        return self.cls_label if self.cls_label is not None else self.det_label

    @property
    def score(self) -> float | None:
        """Final resolved confidence score matching ``label``."""

        return self.cls_score if self.cls_label is not None else self.det_score

    def to_schema(self) -> TrackedDetectionSchema:
        """Convert to a validated Pydantic TrackedDetectionSchema."""

        final_score = self.score
        return TrackedDetectionSchema(
            track_id=self.track_id,
            bbox=self.bbox,
            label=self.label,
            score=round(final_score, 4) if final_score is not None else None,
            det_class_id=self.det_class_id,
            det_label=self.det_label,
            det_score=round(self.det_score, 4) if self.det_score is not None else None,
            cls_class_id=self.cls_class_id,
            cls_label=self.cls_label,
            cls_score=round(self.cls_score, 4) if self.cls_score is not None else None,
            first_seen_at=self.first_seen_at,
            last_seen_at=self.last_seen_at,
            duration_seconds=round(self.duration_seconds, 3),
            frames_seen=self.frames_seen,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize prediction to a JSON-friendly dictionary."""

        return self.to_schema().model_dump(mode="json")


class InferenceResult(BaseRuntimeModel):
    """Output of running the inference + tracking pipeline on one frame."""

    annotated_frame: np.ndarray
    detections: list[DetectionClassificationItem] = Field(default_factory=list)
    latency_ms: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
