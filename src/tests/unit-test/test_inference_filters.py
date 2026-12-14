import numpy as np
import pytest

from vision_trains.constants import FilterType
from vision_trains.core.inference.filters import apply_filters, available_filters


def _sample_bgr_frame() -> np.ndarray:
    """Create a synthetic colorful BGR image with gradient structure."""

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[:, :, 0] = 40
    frame[:, :, 1] = 120
    frame[:, :, 2] = 220
    frame[16:48, 16:48] = (200, 50, 30)
    return frame


def test_available_filters_contains_grayscale() -> None:
    """Grayscale and other standard filters are exposed."""

    names = available_filters()
    assert FilterType.GRAYSCALE.value in names
    assert len(names) == len(FilterType)


def test_grayscale_filter_produces_equal_bgr_channels() -> None:
    """Grayscale filter converts image to 3 identical channels."""

    frame = _sample_bgr_frame()
    filtered = apply_filters(frame, [FilterType.GRAYSCALE])
    assert filtered.shape == frame.shape
    assert filtered.dtype == np.uint8
    assert np.array_equal(filtered[:, :, 0], filtered[:, :, 1])
    assert np.array_equal(filtered[:, :, 1], filtered[:, :, 2])


def test_all_filters_preserve_shape_and_dtype() -> None:
    """Every registered filter preserves (H, W, 3) uint8 output."""

    frame = _sample_bgr_frame()
    for filter_type in FilterType:
        filtered = apply_filters(frame, [filter_type])
        assert filtered.shape == frame.shape
        assert filtered.dtype == np.uint8


def test_chained_filters_and_invalid_filter() -> None:
    """Multiple filters can be chained, and unknown filter names raise ValueError."""

    frame = _sample_bgr_frame()
    chained = apply_filters(frame, ["grayscale", "mirror", "invert"])
    assert chained.shape == frame.shape
    assert chained.dtype == np.uint8

    with pytest.raises(ValueError):
        apply_filters(frame, ["nonexistent_filter"])
