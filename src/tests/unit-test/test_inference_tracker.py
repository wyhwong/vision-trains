from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np

from vision_trains.core.inference.tracker import LightweightObjectTracker, compute_iou_matrix


@dataclass
class _DummyDetection:
    """Minimal detection object used to exercise LightweightObjectTracker."""

    bbox: list[int]
    det_class_id: int
    track_id: int = 0
    first_seen_at: datetime | None = None
    last_seen_at: datetime | None = None
    duration_seconds: float = 0.0
    frames_seen: int = 0


def test_compute_iou_matrix_exact_and_disjoint() -> None:
    """Verify exact overlap yields 1.0 and disjoint boxes yield 0.0."""

    boxes_a = np.array([[0, 0, 50, 50], [100, 100, 150, 150]], dtype=np.float32)
    boxes_b = np.array([[0, 0, 50, 50], [200, 200, 250, 250]], dtype=np.float32)
    iou = compute_iou_matrix(boxes_a, boxes_b)
    assert iou.shape == (2, 2)
    assert np.isclose(iou[0, 0], 1.0)
    assert np.isclose(iou[0, 1], 0.0)
    assert np.isclose(iou[1, 0], 0.0)


def test_tracker_preserves_identity_and_duration_across_frames() -> None:
    """Same moving object keeps its track_id and accumulates accurate duration_seconds."""

    tracker = LightweightObjectTracker(iou_threshold=0.3, max_missed_frames=3)
    t0 = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)

    # Frame 1 at t=100.0s
    d1 = _DummyDetection(bbox=[10, 10, 60, 60], det_class_id=1)
    d2 = _DummyDetection(bbox=[100, 100, 150, 150], det_class_id=2)
    tracker.update([d1, d2], now_monotonic=100.0, now_utc=t0)
    assert d1.track_id == 1
    assert d2.track_id == 2
    assert d1.duration_seconds == 0.0
    assert d1.frames_seen == 1

    # Frame 2 at t=101.5s: both objects shift slightly
    d1_next = _DummyDetection(bbox=[16, 12, 66, 62], det_class_id=1)
    d2_next = _DummyDetection(bbox=[104, 102, 154, 152], det_class_id=2)
    tracker.update([d1_next, d2_next], now_monotonic=101.5, now_utc=t0 + timedelta(seconds=1.5))
    assert d1_next.track_id == 1
    assert d2_next.track_id == 2
    assert d1_next.duration_seconds == 1.5
    assert d1_next.frames_seen == 2
    assert d1_next.first_seen_at == t0
    assert d1_next.last_seen_at == t0 + timedelta(seconds=1.5)


def test_tracker_survives_brief_occlusion_and_expires_after_max_missed() -> None:
    """Track survives brief missed frames and expires cleanly after max_missed_frames."""

    tracker = LightweightObjectTracker(iou_threshold=0.3, max_missed_frames=2)
    t0 = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)

    d_init = _DummyDetection(bbox=[20, 20, 80, 80], det_class_id=1)
    tracker.update([d_init], now_monotonic=10.0, now_utc=t0)
    assert d_init.track_id == 1

    # 1 missed frame (within tolerance of 2)
    tracker.update([], now_monotonic=11.0, now_utc=t0 + timedelta(seconds=1))
    assert tracker.active_track_count == 1

    # Object reappears at t=12.0s -> keeps track_id=1 with duration=2.0s
    d_reappear = _DummyDetection(bbox=[22, 22, 82, 82], det_class_id=1)
    tracker.update([d_reappear], now_monotonic=12.0, now_utc=t0 + timedelta(seconds=2))
    assert d_reappear.track_id == 1
    assert d_reappear.duration_seconds == 2.0

    # 3 consecutive missed frames (> max_missed_frames=2) -> track expires
    for step in range(3):
        tracker.update([], now_monotonic=13.0 + step, now_utc=t0 + timedelta(seconds=3 + step))
    assert tracker.active_track_count == 0

    # New appearance gets a fresh track_id
    d_new = _DummyDetection(bbox=[20, 20, 80, 80], det_class_id=1)
    tracker.update([d_new], now_monotonic=20.0, now_utc=t0 + timedelta(seconds=10))
    assert d_new.track_id == 2
    assert d_new.duration_seconds == 0.0


def test_tracker_separates_different_classes_with_overlapping_boxes() -> None:
    """Different detector classes at the same coordinates do not swap track IDs."""

    tracker = LightweightObjectTracker(iou_threshold=0.3, max_missed_frames=5)
    t0 = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)

    d_cat = _DummyDetection(bbox=[10, 10, 60, 60], det_class_id=1)
    tracker.update([d_cat], now_monotonic=1.0, now_utc=t0)
    assert d_cat.track_id == 1

    d_dog = _DummyDetection(bbox=[10, 10, 60, 60], det_class_id=2)
    tracker.update([d_dog], now_monotonic=2.0, now_utc=t0 + timedelta(seconds=1))
    assert d_dog.track_id == 2
