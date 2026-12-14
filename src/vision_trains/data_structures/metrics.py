import numpy as np
from pydantic import Field

from vision_trains.data_structures.base import BaseDataModel, BaseRuntimeModel


class DetectionMetricsResult(BaseRuntimeModel):
    """Aggregated COCO-style object detection evaluation metrics."""

    map_score: float
    map_50: float
    map_75: float
    precision: float
    recall: float
    per_class_ap: dict[int, float]
    pr_curves: dict[int, tuple[np.ndarray, np.ndarray]]


class ClassMetricsEntry(BaseDataModel):
    """Per-class precision, recall, F1, average precision, and support."""

    class_id: int
    precision: float
    recall: float
    f1: float
    average_precision: float | None = None
    support: int


class ErrorSample(BaseDataModel):
    """Metadata for a single misclassified evaluation sample."""

    sample_index: int
    true_label: int
    pred_label: int
    confidence: float
    error_score: float


class ErrorAnalysisReport(BaseDataModel):
    """Structured classification error analysis report saved during evaluation."""

    backbone: str
    num_samples: int
    num_errors: int
    error_rate: float
    macro_f1: float
    per_class_metrics: list[ClassMetricsEntry] = Field(default_factory=list)
    top_errors: list[ErrorSample] = Field(default_factory=list)
    pr_curve_path: str | None = None
    gallery_path: str | None = None
    report_path: str | None = None


class DetectionErrorEntry(BaseDataModel):
    """Summary of false positives and false negatives for a single detection frame."""

    sample_index: int
    num_ground_truth: int
    num_predictions: int
    false_positives: int
    false_negatives: int
    max_fp_score: float


class DetectionErrorReport(BaseDataModel):
    """Structured object detection error analysis report saved during evaluation."""

    backbone: str
    num_samples: int
    total_false_positives: int
    total_false_negatives: int
    worst_samples: list[DetectionErrorEntry] = Field(default_factory=list)
    gallery_path: str | None = None
    report_path: str | None = None


class ExplainabilitySummary(BaseDataModel):
    """Summary of Grad-CAM explainability outputs saved during evaluation."""

    backbone: str
    target_layer: str | None = None
    num_samples: int = 0
    grid_path: str | None = None
