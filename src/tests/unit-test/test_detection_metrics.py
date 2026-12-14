import numpy as np
import torch

from vision_trains.core.model.metrics import compute_average_precision, evaluate_detections


def test_compute_average_precision_perfect() -> None:
    """Perfect precision across all recall levels yields AP = 1.0."""

    recalls = np.array([0.25, 0.5, 0.75, 1.0])
    precisions = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.isclose(compute_average_precision(recalls, precisions), 1.0)


def test_compute_average_precision_empty() -> None:
    """Empty recall/precision arrays yield AP = 0.0."""

    assert compute_average_precision(np.array([]), np.array([])) == 0.0


def test_evaluate_detections_perfect_match() -> None:
    """Exact ground-truth boxes yield mAP = 1.0, mAP@50 = 1.0, and mAP@75 = 1.0."""

    targets = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 100.0, 100.0]]),
            "labels": torch.tensor([1, 2]),
        }
    ]
    predictions = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 100.0, 100.0]]),
            "labels": torch.tensor([1, 2]),
            "scores": torch.tensor([0.95, 0.90]),
        }
    ]
    result = evaluate_detections(predictions=predictions, targets=targets, num_classes=2)
    assert np.isclose(result.map_score, 1.0)
    assert np.isclose(result.map_50, 1.0)
    assert np.isclose(result.map_75, 1.0)
    assert np.isclose(result.precision, 1.0)
    assert np.isclose(result.recall, 1.0)
    assert np.isclose(result.per_class_ap[1], 1.0)
    assert np.isclose(result.per_class_ap[2], 1.0)


def test_evaluate_detections_no_overlap() -> None:
    """Completely disjoint predictions yield mAP = 0.0."""

    targets = [
        {
            "boxes": torch.tensor([[0.0, 0.0, 20.0, 20.0]]),
            "labels": torch.tensor([1]),
        }
    ]
    predictions = [
        {
            "boxes": torch.tensor([[80.0, 80.0, 100.0, 100.0]]),
            "labels": torch.tensor([1]),
            "scores": torch.tensor([0.9]),
        }
    ]
    result = evaluate_detections(predictions=predictions, targets=targets, num_classes=2)
    assert result.map_score == 0.0
    assert result.map_50 == 0.0
    assert result.recall == 0.0


def test_evaluate_detections_empty_predictions() -> None:
    """Empty predictions yield zero mAP without raising errors."""

    targets = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0]]),
            "labels": torch.tensor([1]),
        }
    ]
    predictions = [
        {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "scores": torch.zeros((0,)),
        }
    ]
    result = evaluate_detections(predictions=predictions, targets=targets, num_classes=2)
    assert result.map_score == 0.0
    assert result.per_class_ap[1] == 0.0
