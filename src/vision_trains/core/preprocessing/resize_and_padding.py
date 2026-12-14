from typing import Any

import torchvision.transforms.v2 as v2
from torch import nn
from torchvision.transforms.v2 import functional as F

from vision_trains import constants
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def compute_resize_and_pad(
    orig_h: int,
    orig_w: int,
    target_h: int,
    target_w: int,
    padding: constants.PaddingType | None,
) -> tuple[tuple[int, int], list[int]]:
    """Compute aspect-ratio-preserving ``(new_h, new_w)`` and ``[pad_left, pad_top, pad_right, pad_bottom]``."""

    if orig_h / target_h < orig_w / target_w:
        new_h, new_w = max(1, int(orig_h * (target_w / orig_w))), target_w
    else:
        new_w, new_h = max(1, int(orig_w * (target_h / orig_h))), target_h

    pad_w = target_w - new_w
    pad_h = target_h - new_h

    padding_map: dict[constants.PaddingType, list[int]] = {
        constants.PaddingType.TOPLEFT: [0, 0, pad_w, pad_h],
        constants.PaddingType.TOPRIGHT: [pad_w, 0, 0, pad_h],
        constants.PaddingType.BOTTOMLEFT: [0, pad_h, pad_w, 0],
        constants.PaddingType.BOTTOMRIGHT: [pad_w, pad_h, 0, 0],
        constants.PaddingType.CENTER: [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2],
    }

    if padding not in padding_map:
        local_logger.error("Invalid padding type: %s", padding)
        raise ValueError(f"Invalid padding type: {padding}")

    return (new_h, new_w), padding_map[padding]


def get_resize_and_padding_transforms(
    width: int,
    height: int,
    interpolation: constants.InterpolationType,
    padding: constants.PaddingType | None = None,
    maintain_aspect_ratio: bool = False,
) -> list[nn.Module]:
    """Function to get the resize and padding transforms.

    Args:
        width (int): The width of the image.
        height (int): The height of the image.
        interpolation (constants.InterpolationType): The interpolation type.
        padding (constants.PaddingType | None): The padding type.
        maintain_aspect_ratio (bool): Whether to maintain the aspect ratio.

    Returns:
        list[nn.Module]: The list of resize and padding transforms.
    """

    return [ResizeAndPadding(width, height, interpolation, padding, maintain_aspect_ratio)]


class ResizeAndPadding(nn.Module):
    """Resize images (and optional detection targets) to specified dimensions with optional aspect-ratio padding."""

    def __init__(
        self,
        width: int,
        height: int,
        interpolation: constants.InterpolationType,
        padding: constants.PaddingType | None = None,
        maintain_aspect_ratio: bool = False,
    ) -> None:
        """Initialize the ResizeAndPadding layer.

        Args:
            width (int): The target width of the image.
            height (int): The target height of the image.
            interpolation (constants.InterpolationType): The interpolation type.
            padding (constants.PaddingType | None): The padding alignment type.
            maintain_aspect_ratio (bool): Whether to maintain the aspect ratio.
        """

        super().__init__()

        self._w = width
        self._h = height
        self._padding = padding
        self._interpolation = getattr(v2.InterpolationMode, interpolation.value.upper())
        self._maintain_aspect_ratio = maintain_aspect_ratio

    def _compute_resize_and_pad(self, orig_h: int, orig_w: int) -> tuple[tuple[int, int], list[int]]:
        """Compute scaled ``(new_h, new_w)`` and ``[pad_left, pad_top, pad_right, pad_bottom]``."""

        return compute_resize_and_pad(orig_h, orig_w, self._h, self._w, self._padding)

    def _apply_to_item(self, item: Any, size: tuple[int, int], pad: list[int] | None) -> Any:
        """Apply resize and optional padding to an image tensor or detection target dict."""

        if isinstance(item, dict):
            updated = dict(item)
            if "boxes" in updated:
                boxes = F.resize(updated["boxes"], list(size))
                if pad is not None:
                    boxes = F.pad(boxes, pad)
                updated["boxes"] = boxes
            return updated

        resized = F.resize(item, list(size), interpolation=self._interpolation, antialias=True)
        if pad is not None:
            resized = F.pad(resized, pad, fill=0)
        return resized

    def forward(self, *inputs: Any) -> Any:
        """Resize image (and optional detection target) to the specified dimensions."""

        image = inputs[0]
        if not self._maintain_aspect_ratio:
            size = (self._h, self._w)
            pad = None
        else:
            orig_h, orig_w = F.get_size(image)
            size, pad = self._compute_resize_and_pad(orig_h, orig_w)

        if len(inputs) == 1:
            return self._apply_to_item(image, size, pad)

        return tuple(self._apply_to_item(item, size, pad) for item in inputs)
