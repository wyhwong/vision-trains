import pytest

from vision_trains import constants
from vision_trains.data_structures import configs as config


def test_init_resize_config_valid_combinations() -> None:
    """ResizeConfig accepts all interpolation x padding combinations (with/without aspect ratio)."""

    for interpolation in constants.InterpolationType:
        assert config.ResizeConfig(
            width=224, height=224, interpolation=interpolation, padding=None, maintain_aspect_ratio=False
        )
        for padding in constants.PaddingType:
            assert config.ResizeConfig(
                width=224, height=224, interpolation=interpolation, padding=padding, maintain_aspect_ratio=True
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 224, "height": 224, "padding": constants.PaddingType.CENTER, "maintain_aspect_ratio": False},
        {"width": 224, "height": 224, "padding": None, "maintain_aspect_ratio": True},
        {"width": 224, "height": 224, "interpolation": "INVALID"},
        {"width": 224, "height": 224, "padding": "INVALID", "maintain_aspect_ratio": True},
        {"width": -1, "height": 224},
        {"width": 224, "height": -1},
    ],
)
def test_init_resize_config_rejects_invalid_params(kwargs: dict) -> None:
    """ResizeConfig rejects invalid dimensions, enum values, and padding/aspect-ratio mismatches."""

    with pytest.raises(ValueError):
        config.ResizeConfig(**kwargs)


def test_init_spatial_transform_config() -> None:
    """SpatialTransformConfig accepts valid probability, rotation, and crop combinations."""

    for allow_center_crop in (True, False):
        for allow_random_crop in (True, False):
            assert config.SpatialTransformConfig(
                hflip_prob=0.5,
                vflip_prob=0.5,
                max_rotate_in_degree=45,
                allow_center_crop=allow_center_crop,
                allow_random_crop=allow_random_crop,
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hflip_prob": -0.1, "vflip_prob": 0.5},
        {"hflip_prob": 1.1, "vflip_prob": 0.5},
        {"hflip_prob": 0.5, "vflip_prob": -0.1},
        {"hflip_prob": 0.5, "vflip_prob": 1.1},
        {"hflip_prob": 0.5, "vflip_prob": 0.5, "max_rotate_in_degree": -0.1},
        {"hflip_prob": 0.5, "vflip_prob": 0.5, "max_rotate_in_degree": 180.1},
    ],
)
def test_init_spatial_transform_config_rejects_out_of_bounds(kwargs: dict) -> None:
    """SpatialTransformConfig rejects out-of-range flip probabilities and rotation degrees."""

    with pytest.raises(ValueError):
        config.SpatialTransformConfig(**kwargs)


def test_init_color_and_preprocessing_config() -> None:
    """ColorTransformConfig and PreprocessingConfig initialize with valid defaults."""

    for allow_gray_scale in (True, False):
        for allow_random_color in (True, False):
            assert config.ColorTransformConfig(allow_gray_scale=allow_gray_scale, allow_random_color=allow_random_color)

    c = config.PreprocessingConfig(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], resize_config=config.ResizeConfig(width=224, height=224)
    )
    assert c
