import threading
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from PIL import Image

from vision_trains import constants
from vision_trains.core.inference._deps import require_cv2
from vision_trains.core.inference.filters import apply_filters, resolve_filter_name
from vision_trains.core.inference.tracker import LightweightObjectTracker
from vision_trains.core.model.facade import ModelFacade
from vision_trains.core.preprocessing import Preprocessor
from vision_trains.core.preprocessing.resize_and_padding import compute_resize_and_pad
from vision_trains.data_structures import DetectionClassificationItem, InferenceResult
from vision_trains.data_structures import configs as config
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def resolve_device(device: str) -> torch.device:
    """Resolve ``auto`` or explicit device strings into a ``torch.device``."""

    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def _compute_padding_offsets(
    resize_cfg: config.ResizeConfig,
    orig_h: int,
    orig_w: int,
) -> tuple[float, float, int, int]:
    """Compute inverse resize scale and padding offsets ``(scale_x, scale_y, pad_left, pad_top)``."""

    target_w, target_h = resize_cfg.width, resize_cfg.height
    if not resize_cfg.maintain_aspect_ratio:
        return orig_w / target_w, orig_h / target_h, 0, 0

    (new_h, new_w), pad = compute_resize_and_pad(
        orig_h=orig_h,
        orig_w=orig_w,
        target_h=target_h,
        target_w=target_w,
        padding=resize_cfg.padding or constants.PaddingType.TOPLEFT,
    )
    return orig_w / new_w, orig_h / new_h, pad[0], pad[1]


def _rescale_box(
    box: list[float],
    resize_cfg: config.ResizeConfig,
    orig_h: int,
    orig_w: int,
) -> list[int] | None:
    """Map a box from detector input space back to original frame pixel coordinates."""

    scale_x, scale_y, pad_left, pad_top = _compute_padding_offsets(resize_cfg, orig_h, orig_w)
    x1 = int(np.clip((box[0] - pad_left) * scale_x, 0, orig_w))
    y1 = int(np.clip((box[1] - pad_top) * scale_y, 0, orig_h))
    x2 = int(np.clip((box[2] - pad_left) * scale_x, 0, orig_w))
    y2 = int(np.clip((box[3] - pad_top) * scale_y, 0, orig_h))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _resolve_detector_label(det_id: int, det_labels: dict[int, str], num_classes: int) -> str:
    """Resolve a human-readable detector label, supporting both 1-indexed maps and ``{0: 'object'}``."""

    if det_id in det_labels:
        return det_labels[det_id]
    if 0 in det_labels and (det_id - 1) in det_labels:
        return det_labels[det_id - 1]
    if num_classes == 1 and not det_labels:
        return "object"
    return f"det_{det_id}"


def _format_overlay_caption(item: DetectionClassificationItem) -> str:
    """Format an overlay label: classifier label overrides detector label when provided."""

    parts: list[str] = [f"#{item.track_id}"]
    if item.label is not None and item.score is not None:
        parts.append(f"{item.label} {item.score:.2f}")
    elif item.label is not None:
        parts.append(item.label)
    parts.append(f"({item.duration_seconds:.1f}s)")
    return " ".join(parts)


def draw_inference_overlays(
    frame_bgr: np.ndarray,
    detections: list[DetectionClassificationItem],
) -> np.ndarray:
    """Draw tracked bounding boxes, IDs, detector/classifier labels, and existence duration."""

    cv2 = require_cv2()
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    for item in detections:
        x1, y1, x2, y2 = item.bbox
        color = constants.BOX_PALETTE[item.track_id % len(constants.BOX_PALETTE)]
        is_full_frame = item.det_class_id is None and x1 == 0 and y1 == 0 and x2 == w and y2 == h
        if not is_full_frame:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        caption = _format_overlay_caption(item)
        (text_w, text_h), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        if is_full_frame:
            label_top = 8
            label_left = 8
        else:
            label_top = max(0, y1 - text_h - baseline - 6)
            label_left = x1
        label_bottom = label_top + text_h + baseline + 6
        label_right = min(canvas.shape[1], label_left + text_w + 8)
        cv2.rectangle(canvas, (label_left, label_top), (label_right, label_bottom), color, -1)
        cv2.putText(
            canvas,
            caption,
            (label_left + 4, label_bottom - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


class InferencePipeline:
    """Real-time single-stage or two-stage inference pipeline with object tracking and frame filters."""

    def __init__(self, inference_config: config.InferenceConfig) -> None:
        """Initialize configured detector and/or classifier, preprocessors, tracker, and live filter state.

        Args:
            inference_config (config.InferenceConfig): Complete inference configuration.
        """

        self._config = inference_config
        self._lock = threading.Lock()
        self._device = resolve_device(inference_config.device)

        self._det_preprocessor: Preprocessor | None = None
        self._det_transform: Any = None
        self._detector: Any = None
        if inference_config.detector is not None and inference_config.detector_preprocessing is not None:
            self._det_preprocessor = Preprocessor(
                preprocessing_config=inference_config.detector_preprocessing,
                task=constants.TaskType.DETECTION,
            )
            self._det_transform = self._det_preprocessor.get_inference_transforms()
            local_logger.info("Loading inference detector on device %s...", self._device)
            self._detector = ModelFacade._build_model(  # pylint: disable=protected-access
                model_config=inference_config.detector,
                score_threshold=inference_config.score_threshold,
                image_mean=self._det_preprocessor.mean,
                image_std=self._det_preprocessor.std,
            ).to(self._device)
            self._detector.eval()

        self._cls_preprocessor: Preprocessor | None = None
        self._cls_transform: Any = None
        self._classifier: Any = None
        if inference_config.classifier is not None and inference_config.classifier_preprocessing is not None:
            self._cls_preprocessor = Preprocessor(
                preprocessing_config=inference_config.classifier_preprocessing,
                task=constants.TaskType.CLASSIFICATION,
            )
            self._cls_transform = self._cls_preprocessor.get_inference_transforms()
            local_logger.info("Loading inference classifier on device %s...", self._device)
            self._classifier = ModelFacade._build_model(  # pylint: disable=protected-access
                model_config=inference_config.classifier,
            ).to(self._device)
            self._classifier.eval()

        self._tracker = self.create_tracker()

        self._active_filters: list[str] = [resolve_filter_name(f) for f in inference_config.active_filters]
        self._score_threshold: float = float(inference_config.score_threshold)
        self._apply_filters_to_model: bool = inference_config.apply_filters_to_model
        self._show_overlays: bool = inference_config.show_overlays

    def create_tracker(self) -> LightweightObjectTracker:
        """Create a fresh LightweightObjectTracker matching this pipeline's config."""

        return LightweightObjectTracker(
            iou_threshold=self._config.tracker_iou_threshold,
            max_missed_frames=self._config.tracker_max_missed_frames,
        )

    @property
    def device(self) -> torch.device:
        """Return the active inference device."""

        return self._device

    @property
    def deployment_mode(self) -> str:
        """Return ``'two_stage'``, ``'detector_only'``, or ``'classifier_only'``."""

        return self._config.deployment_mode

    def reset_tracker(self) -> None:
        """Reset active object tracks (e.g. when switching camera or stream source)."""

        with self._lock:
            self._tracker.reset()

    def get_settings(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of current runtime inference settings."""

        with self._lock:
            return {
                "active_filters": list(self._active_filters),
                "score_threshold": self._score_threshold,
                "apply_filters_to_model": self._apply_filters_to_model,
                "show_overlays": self._show_overlays,
                "device": str(self._device),
                "deployment_mode": self._config.deployment_mode,
                "detector_backbone": str(self._config.detector.backbone) if self._config.detector else None,
                "classifier_backbone": str(self._config.classifier.backbone) if self._config.classifier else None,
                "query_endpoints_enabled": self._config.enable_query_endpoints,
            }

    def update_settings(
        self,
        active_filters: list[constants.FilterType | str] | None = None,
        score_threshold: float | None = None,
        apply_filters_to_model: bool | None = None,
        show_overlays: bool | None = None,
    ) -> dict[str, Any]:
        """Dynamically update active filters, thresholds, and display toggles."""

        with self._lock:
            if active_filters is not None:
                self._active_filters = [resolve_filter_name(f) for f in active_filters]
            if score_threshold is not None:
                if score_threshold < 0.0 or score_threshold > 1.0:
                    raise ValueError("score_threshold must be between 0 and 1.")
                self._score_threshold = float(score_threshold)
            if apply_filters_to_model is not None:
                self._apply_filters_to_model = bool(apply_filters_to_model)
            if show_overlays is not None:
                self._show_overlays = bool(show_overlays)

        return self.get_settings()

    def _run_detector(
        self,
        frame_rgb: np.ndarray,
        score_threshold: float,
    ) -> list[tuple[list[int], int, float]]:
        """Run Stage 1 object detection and return ``(bbox_xyxy, det_class_id, det_score)``."""

        if self._detector is None or self._config.detector_preprocessing is None:
            return []

        orig_h, orig_w = frame_rgb.shape[:2]
        pil_img = Image.fromarray(frame_rgb)
        tensor = self._det_transform(pil_img).to(self._device)

        with torch.inference_mode():
            outputs = self._detector([tensor])

        pred = outputs[0]
        boxes = pred["boxes"].detach().cpu().tolist()
        labels = pred["labels"].detach().cpu().tolist()
        scores = pred["scores"].detach().cpu().tolist()

        resize_cfg = self._config.detector_preprocessing.resize_config
        results: list[tuple[list[int], int, float]] = []
        for box, label_id, score in zip(boxes, labels, scores):
            if float(score) < score_threshold:
                continue
            scaled = _rescale_box(box, resize_cfg, orig_h, orig_w)
            if scaled is not None:
                results.append((scaled, int(label_id), float(score)))
        return results

    def _run_classifier_batch(
        self,
        crop_tensors: list[torch.Tensor],
    ) -> tuple[list[int], list[float]]:
        """Run the classifier model on a non-empty list of preprocessed CHW tensors."""

        batch = torch.stack(crop_tensors).to(self._device)
        with torch.inference_mode():
            logits = self._classifier(batch)
            probs = torch.softmax(logits, dim=1)
        top_scores, top_indices = probs.max(dim=1)
        return top_indices.detach().cpu().tolist(), top_scores.detach().cpu().tolist()

    def _run_classifier_on_crops(
        self,
        frame_rgb: np.ndarray,
        det_results: list[tuple[list[int], int, float]],
    ) -> list[DetectionClassificationItem]:
        """Crop each detected object from the full image, resize via classifier transforms, and classify."""

        if not det_results:
            return []

        det_labels = self._config.detector_labels or {}
        det_num_classes = self._config.detector.num_classes if self._config.detector is not None else 0
        if self._classifier is None:
            return [
                DetectionClassificationItem(
                    bbox=bbox,
                    det_class_id=det_id,
                    det_label=_resolve_detector_label(det_id, det_labels, det_num_classes),
                    det_score=det_score,
                )
                for bbox, det_id, det_score in det_results
            ]

        crop_tensors: list[torch.Tensor] = []
        for (x1, y1, x2, y2), _, _ in det_results:
            crop_pil = Image.fromarray(frame_rgb[y1:y2, x1:x2])
            crop_tensors.append(self._cls_transform(crop_pil))

        cls_indices, cls_scores = self._run_classifier_batch(crop_tensors)
        cls_labels = self._config.classifier_labels or {}

        items: list[DetectionClassificationItem] = []
        for (bbox, det_id, det_score), cls_id, cls_score in zip(det_results, cls_indices, cls_scores):
            items.append(
                DetectionClassificationItem(
                    bbox=bbox,
                    det_class_id=det_id,
                    det_label=_resolve_detector_label(det_id, det_labels, det_num_classes),
                    det_score=det_score,
                    cls_class_id=int(cls_id),
                    cls_label=cls_labels.get(int(cls_id), f"cls_{int(cls_id)}"),
                    cls_score=float(cls_score),
                )
            )
        return items

    def _run_classifier_full_frame(self, frame_rgb: np.ndarray) -> list[DetectionClassificationItem]:
        """Classify the full image directly without cropping when no detector is configured."""

        if self._classifier is None:
            return []

        orig_h, orig_w = frame_rgb.shape[:2]
        pil_img = Image.fromarray(frame_rgb)
        tensor = self._cls_transform(pil_img)
        cls_indices, cls_scores = self._run_classifier_batch([tensor])
        cls_labels = self._config.classifier_labels or {}
        cls_id = int(cls_indices[0])
        cls_score = float(cls_scores[0])
        return [
            DetectionClassificationItem(
                bbox=[0, 0, orig_w, orig_h],
                cls_class_id=cls_id,
                cls_label=cls_labels.get(cls_id, f"cls_{cls_id}"),
                cls_score=cls_score,
            )
        ]

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        tracker: LightweightObjectTracker | None = None,
    ) -> InferenceResult:
        """Run configured detection and/or classification, tracking, and frame filters on a single BGR frame."""

        t0 = time.perf_counter()
        with self._lock:
            filters = list(self._active_filters)
            score_threshold = self._score_threshold
            apply_to_model = self._apply_filters_to_model
            show_overlays = self._show_overlays

        filtered_bgr = apply_filters(frame_bgr, filters) if filters else frame_bgr
        model_bgr = filtered_bgr if apply_to_model else frame_bgr
        model_rgb = np.ascontiguousarray(model_bgr[:, :, ::-1])

        if self._detector is not None:
            det_results = self._run_detector(model_rgb, score_threshold=score_threshold)
            items = self._run_classifier_on_crops(model_rgb, det_results)
        else:
            items = self._run_classifier_full_frame(model_rgb)

        now_utc = datetime.now(timezone.utc)
        now_mono = time.monotonic()
        active_tracker = tracker if tracker is not None else self._tracker
        with self._lock:
            items = active_tracker.update(items, now_monotonic=now_mono, now_utc=now_utc)

        output_bgr = draw_inference_overlays(filtered_bgr, items) if show_overlays else filtered_bgr.copy()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return InferenceResult(
            annotated_frame=output_bgr,
            detections=items,
            latency_ms=latency_ms,
            timestamp=now_utc,
        )
