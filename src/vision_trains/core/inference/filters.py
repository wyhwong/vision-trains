from typing import Iterable

import numpy as np

from vision_trains import registry
from vision_trains.constants import SEPIA_MATRIX, SHARPEN_KERNEL, FilterType
from vision_trains.core.inference._deps import require_cv2
from vision_trains.data_structures.type_alias import FilterFn


def _apply_grayscale(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert BGR frame to 3-channel grayscale BGR."""

    cv2 = require_cv2()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _apply_gaussian_blur(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply a smooth Gaussian blur to the BGR frame."""

    cv2 = require_cv2()
    return cv2.GaussianBlur(frame_bgr, (9, 9), 0)


def _apply_edge_detection(frame_bgr: np.ndarray) -> np.ndarray:
    """Detect edges using Canny and return a 3-channel BGR visualization."""

    cv2 = require_cv2()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def _apply_sharpen(frame_bgr: np.ndarray) -> np.ndarray:
    """Sharpen frame details with a 3x3 unsharp kernel."""

    cv2 = require_cv2()
    return cv2.filter2D(frame_bgr, -1, SHARPEN_KERNEL)


def _apply_invert(frame_bgr: np.ndarray) -> np.ndarray:
    """Invert pixel intensities."""

    return (255 - frame_bgr).astype(np.uint8)


def _apply_sepia(frame_bgr: np.ndarray) -> np.ndarray:
    """Apply a warm sepia tone matrix to a BGR frame."""

    transformed = frame_bgr.astype(np.float32) @ SEPIA_MATRIX.T
    return np.clip(transformed, 0, 255).astype(np.uint8)


def _apply_clahe(frame_bgr: np.ndarray) -> np.ndarray:
    """Enhance local contrast via CLAHE on the L-channel in LAB color space."""

    cv2 = require_cv2()
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(l_channel)
    merged = cv2.merge((enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _apply_mirror(frame_bgr: np.ndarray) -> np.ndarray:
    """Flip the frame horizontally."""

    cv2 = require_cv2()
    return cv2.flip(frame_bgr, 1)


FILTER_REGISTRY: dict[FilterType, FilterFn] = {
    FilterType.GRAYSCALE: _apply_grayscale,
    FilterType.GAUSSIAN_BLUR: _apply_gaussian_blur,
    FilterType.EDGE_DETECTION: _apply_edge_detection,
    FilterType.SHARPEN: _apply_sharpen,
    FilterType.INVERT: _apply_invert,
    FilterType.SEPIA: _apply_sepia,
    FilterType.CLAHE: _apply_clahe,
    FilterType.MIRROR: _apply_mirror,
}


def available_filters() -> list[str]:
    """Return the list of supported built-in and custom-registered filter names."""

    builtin = [f.value for f in FilterType]
    custom = [name for name in registry.list_custom_filters() if name not in builtin]
    return builtin + custom


def resolve_filter_name(item: FilterType | str) -> str:
    """Validate and normalize a built-in or custom filter name."""

    name = item.value if isinstance(item, FilterType) else str(item)
    if registry.get_custom_filter(name) is not None:
        return name
    try:
        return FilterType(name).value
    except ValueError as exc:
        raise ValueError(f"Unknown frame filter '{item}'. Available: {available_filters()}") from exc


def apply_filters(frame_bgr: np.ndarray, filters: Iterable[FilterType | str]) -> np.ndarray:
    """Apply an ordered sequence of built-in or custom frame filters to a BGR uint8 image.

    Args:
        frame_bgr (np.ndarray): Input BGR image array of shape ``(H, W, 3)``.
        filters (Iterable[FilterType | str]): Sequence of filters to apply.

    Returns:
        np.ndarray: Filtered BGR uint8 image of shape ``(H, W, 3)``.
    """

    output = frame_bgr
    for item in filters:
        name = item.value if isinstance(item, FilterType) else str(item)
        custom_fn = registry.get_custom_filter(name)
        if custom_fn is not None:
            output = custom_fn(output)
        else:
            filter_type = item if isinstance(item, FilterType) else FilterType(item)
            output = FILTER_REGISTRY[filter_type](output)
    return output
