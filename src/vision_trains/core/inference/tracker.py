import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two ``(N, 4)`` and ``(M, 4)`` XYXY arrays."""

    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def _box_center(bbox: list[int] | np.ndarray) -> tuple[float, float]:
    """Return the ``(cx, cy)`` center of an XYXY bounding box."""

    return (float(bbox[0]) + float(bbox[2])) * 0.5, (float(bbox[1]) + float(bbox[3])) * 0.5


@dataclass
class _TrackState:
    """Internal state for a single tracked object across frames."""

    track_id: int
    bbox: list[int]
    det_class_id: int | None
    velocity: tuple[float, float]
    first_seen_monotonic: float
    first_seen_at: datetime
    last_seen_at: datetime
    frames_seen: int = 1
    missed_frames: int = 0
    last_payload: Any = None

    def predicted_bbox(self) -> np.ndarray:
        """Predict next-frame bounding box using constant-velocity centroid shift."""

        vx, vy = self.velocity
        return np.array(
            [
                self.bbox[0] + vx,
                self.bbox[1] + vy,
                self.bbox[2] + vx,
                self.bbox[3] + vy,
            ],
            dtype=np.float32,
        )

    def update(self, new_bbox: list[int], now_utc: datetime, payload: Any) -> None:
        """Update track position, smoothed velocity, timestamps, and latest payload."""

        old_cx, old_cy = _box_center(self.bbox)
        new_cx, new_cy = _box_center(new_bbox)
        dx, dy = new_cx - old_cx, new_cy - old_cy
        self.velocity = (0.5 * self.velocity[0] + 0.5 * dx, 0.5 * self.velocity[1] + 0.5 * dy)
        self.bbox = list(new_bbox)
        self.last_seen_at = now_utc
        self.frames_seen += 1
        self.missed_frames = 0
        self.last_payload = payload

    def mark_missed(self) -> None:
        """Advance track without a new measurement and decay velocity."""

        self.missed_frames += 1
        pred = self.predicted_bbox()
        self.bbox = [int(round(v)) for v in pred.tolist()]
        self.velocity = (self.velocity[0] * 0.5, self.velocity[1] * 0.5)


class LightweightObjectTracker:
    """Lightweight SORT-style multi-object tracker using constant-velocity IoU & Hungarian matching.

    Tracks object identities across video frames with negligible overhead so each detection
    carries a persistent ``track_id`` and accurate ``duration_seconds`` of existence.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 15,
    ) -> None:
        """Initialize the tracker.

        Args:
            iou_threshold (float): Minimum IoU required to associate a detection with an active track.
            max_missed_frames (int): Maximum consecutive unmatched frames before expiring a track.
        """

        self._iou_threshold = float(iou_threshold)
        self._max_missed_frames = int(max_missed_frames)
        self._next_track_id = 1
        self._tracks: dict[int, _TrackState] = {}

    @property
    def active_track_count(self) -> int:
        """Return the number of currently active (non-expired) tracks."""

        return len(self._tracks)

    def reset(self) -> None:
        """Clear all active tracks and reset track IDs."""

        self._tracks.clear()
        self._next_track_id = 1

    def _associate(
        self,
        track_list: list[_TrackState],
        detections: list[Any],
    ) -> tuple[list[tuple[int, int]], set[int], set[int]]:
        """Match active tracks to incoming detections via Hungarian assignment on IoU."""

        if not track_list or not detections:
            return [], set(range(len(track_list))), set(range(len(detections)))

        pred_boxes = np.stack([t.predicted_bbox() for t in track_list], axis=0)
        det_boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        iou_matrix = compute_iou_matrix(pred_boxes, det_boxes)

        # Restrict association to matching class identity to prevent cross-class ID swaps
        for t_idx, track in enumerate(track_list):
            for d_idx, det in enumerate(detections):
                det_key = det.det_class_id if det.det_class_id is not None else getattr(det, "cls_class_id", None)
                if track.det_class_id != det_key:
                    iou_matrix[t_idx, d_idx] = 0.0

        row_indices, col_indices = linear_sum_assignment(-iou_matrix)
        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for r, c in zip(row_indices.tolist(), col_indices.tolist()):
            if iou_matrix[r, c] >= self._iou_threshold:
                matches.append((r, c))
                matched_tracks.add(r)
                matched_dets.add(c)

        unmatched_tracks = set(range(len(track_list))) - matched_tracks
        unmatched_dets = set(range(len(detections))) - matched_dets
        return matches, unmatched_tracks, unmatched_dets

    def _apply_track_metadata(self, det: Any, track: _TrackState, now_monotonic: float) -> Any:
        """Attach persistent tracking metadata and existence duration to a detection item."""

        det.track_id = track.track_id
        det.first_seen_at = track.first_seen_at
        det.last_seen_at = track.last_seen_at
        det.duration_seconds = round(max(0.0, now_monotonic - track.first_seen_monotonic), 3)
        det.frames_seen = track.frames_seen
        return det

    def update(
        self,
        detections: list[Any],
        now_monotonic: float | None = None,
        now_utc: datetime | None = None,
    ) -> list[Any]:
        """Update tracker state with current-frame detections and populate tracking fields.

        Args:
            detections (list[Any]): Current-frame detection items (with ``bbox`` and ``det_class_id``).
            now_monotonic (float | None): Optional monotonic timestamp in seconds (defaults to ``time.monotonic()``).
            now_utc (datetime | None): Optional UTC timestamp (defaults to ``datetime.now(timezone.utc)``).

        Returns:
            list[Any]: The input detection items enriched with ``track_id``, ``first_seen_at``,
            ``last_seen_at``, ``duration_seconds``, and ``frames_seen``.
        """

        mono = time.monotonic() if now_monotonic is None else float(now_monotonic)
        utc = datetime.now(timezone.utc) if now_utc is None else now_utc

        track_list = list(self._tracks.values())
        matches, unmatched_tracks, unmatched_dets = self._associate(track_list, detections)

        for t_idx, d_idx in matches:
            track = track_list[t_idx]
            det = detections[d_idx]
            track.update(new_bbox=det.bbox, now_utc=utc, payload=det)
            self._apply_track_metadata(det, track, mono)

        for t_idx in unmatched_tracks:
            track = track_list[t_idx]
            track.mark_missed()
            if track.missed_frames > self._max_missed_frames:
                self._tracks.pop(track.track_id, None)

        for d_idx in unmatched_dets:
            det = detections[d_idx]
            track_id = self._next_track_id
            self._next_track_id += 1
            det_key = det.det_class_id if det.det_class_id is not None else getattr(det, "cls_class_id", None)
            track = _TrackState(
                track_id=track_id,
                bbox=list(det.bbox),
                det_class_id=det_key,
                velocity=(0.0, 0.0),
                first_seen_monotonic=mono,
                first_seen_at=utc,
                last_seen_at=utc,
                frames_seen=1,
                missed_frames=0,
                last_payload=det,
            )
            self._tracks[track_id] = track
            self._apply_track_metadata(det, track, mono)

        return detections
