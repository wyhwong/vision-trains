from typing import Self

from pydantic import NonNegativeFloat, PositiveInt, field_validator, model_validator

from vision_trains import constants as C
from vision_trains.data_structures.base import BaseDataModel


class ResizeConfig(BaseDataModel):
    """Resize and padding configuration."""

    width: PositiveInt
    height: PositiveInt
    interpolation: C.InterpolationType = C.InterpolationType.BICUBIC
    padding: C.PaddingType | None = None
    maintain_aspect_ratio: bool = False

    @model_validator(mode="after")
    def handling_is_provided_if_maintain_aspect_ratio(self) -> Self:
        """Validate the handling of maintain_aspect_ratio."""

        if self.maintain_aspect_ratio and self.padding is None:
            raise ValueError("padding is expected to be input if maintain_aspect_ratio is True")

        if self.padding is not None and not self.maintain_aspect_ratio:
            raise ValueError("padding is expected to be None if maintain_aspect_ratio is False")

        return self


class SpatialTransformConfig(BaseDataModel):
    """Spatial augmentation configuration."""

    hflip_prob: NonNegativeFloat
    vflip_prob: NonNegativeFloat
    max_rotate_in_degree: NonNegativeFloat = 0.0
    allow_center_crop: bool = False
    allow_random_crop: bool = False

    @field_validator("hflip_prob")
    @classmethod
    def hfilp_prob_is_valid(cls, v: float) -> float:
        """Validate the hflip probability."""

        if v < 0 or v > 1:
            raise ValueError("hflip_prob must be between 0 and 1")
        return v

    @field_validator("vflip_prob")
    @classmethod
    def vfilp_prob_is_valid(cls, v: float) -> float:
        """Validate the vflip probability."""

        if v < 0 or v > 1:
            raise ValueError("vflip_prob must be between 0 and 1")
        return v

    @field_validator("max_rotate_in_degree")
    @classmethod
    def max_rotate_in_degree_is_valid(cls, v: float) -> float:
        """Validate the maximum rotation in degree."""

        if v < 0 or v > 180:
            raise ValueError("max_rotate_in_degree must be between 0 and 180")
        return v


class ColorTransformConfig(BaseDataModel):
    """Color augmentation configuration."""

    allow_gray_scale: bool
    allow_random_color: bool


class PreprocessingConfig(BaseDataModel):
    """Image preprocessing configuration."""

    mean: list[float]
    std: list[float]
    resize_config: ResizeConfig
    spatial_config: SpatialTransformConfig | None = None
    color_config: ColorTransformConfig | None = None
