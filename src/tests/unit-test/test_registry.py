"""Tests for custom backbone and frame filter plugin registries."""

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from torch import nn

import vision_trains
from vision_trains import constants, registry
from vision_trains.core.inference.filters import apply_filters, available_filters
from vision_trains.core.model.utils import initialize_classifier, initialize_detector
from vision_trains.data_structures import configs as config


class _TinyConvNet(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)
        return self.fc(x)


class _DummyDetector(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, images: list[torch.Tensor], targets=None):  # type: ignore[no-untyped-def]
        if targets is not None:
            return {"loss_dummy": self.bias.sum() * 0.0}
        return [
            {
                "boxes": torch.tensor([[4.0, 4.0, 20.0, 20.0]]),
                "labels": torch.tensor([1], dtype=torch.long),
                "scores": torch.tensor([0.9]),
            }
            for _ in images
        ]


@pytest.fixture(autouse=True)
def _clean_registry():
    """Ensure each test starts and ends with clean custom registries."""

    registry.clear_registries()
    yield
    registry.clear_registries()


def test_register_custom_classifier_and_detector() -> None:
    """Custom classifier and detector backbones validate in ModelConfig and instantiate cleanly."""

    @vision_trains.register_backbone("tiny_custom_cnn", task="classification")
    def build_tiny(num_classes: int, weights: str | None = None) -> nn.Module:  # pylint: disable=unused-argument
        return _TinyConvNet(num_classes=num_classes)

    @vision_trains.register_detector("tiny_custom_det")
    def build_det(num_classes: int) -> nn.Module:
        return _DummyDetector(num_classes=num_classes)

    assert "tiny_custom_cnn" in registry.list_custom_backbones(constants.TaskType.CLASSIFICATION)
    assert "tiny_custom_det" in registry.list_custom_backbones(constants.TaskType.DETECTION)
    assert registry.is_classifier_backbone("tiny_custom_cnn")
    assert not registry.is_detector_backbone("tiny_custom_cnn")
    assert registry.is_detector_backbone("tiny_custom_det")

    # Duplicate registration without overwrite fails
    with pytest.raises(ValueError):
        vision_trains.register_classifier("tiny_custom_cnn", builder=build_tiny)

    # Overwrite succeeds
    vision_trains.register_classifier("tiny_custom_cnn", builder=build_tiny, overwrite=True)

    cls_cfg = config.ModelConfig(backbone="tiny_custom_cnn", num_classes=3, weights=None)
    cls_model = initialize_classifier(cls_cfg)
    out = cls_model(torch.randn(2, 3, 16, 16))
    assert out.shape == (2, 3)

    det_cfg = config.ModelConfig(backbone="tiny_custom_det", num_classes=2, weights=None)
    det_model = initialize_detector(det_cfg)
    det_out = det_model([torch.randn(3, 32, 32)])
    assert len(det_out) == 1
    assert det_out[0]["boxes"].shape == (1, 4)

    assert registry.unregister_backbone("tiny_custom_cnn") is True
    assert registry.unregister_backbone("tiny_custom_cnn") is False

    # Unregistered backbone is rejected by ModelConfig
    with pytest.raises(ValidationError):
        config.ModelConfig(backbone="unknown_custom_model", num_classes=2, weights=None)


def test_register_custom_frame_filter() -> None:
    """Custom frame filters integrate with available_filters, apply_filters, and InferenceConfig."""

    @vision_trains.register_filter("blue_boost")
    def blue_boost(frame_bgr: np.ndarray) -> np.ndarray:
        out = frame_bgr.copy()
        out[:, :, 0] = 255
        return out

    assert "blue_boost" in available_filters()
    assert registry.is_registered_filter("blue_boost")

    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    filtered = apply_filters(frame, ["blue_boost"])
    assert int(filtered[:, :, 0].min()) == 255
    assert int(filtered[:, :, 1].max()) == 0

    preproc = config.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5],
        std=[0.25, 0.25, 0.25],
        resize_config=config.ResizeConfig(width=32, height=32),
    )
    inf_cfg = config.InferenceConfig(
        classifier=config.ModelConfig(backbone=constants.ModelBackbone.MOBILENET_V3_SMALL, num_classes=2, weights=None),
        classifier_preprocessing=preproc,
        active_filters=["blue_boost", constants.FilterType.INVERT],
    )
    assert inf_cfg.active_filters == ["blue_boost", constants.FilterType.INVERT]

    # Duplicate filter without overwrite raises ValueError
    with pytest.raises(ValueError):
        vision_trains.register_filter("blue_boost", fn=blue_boost)

    assert registry.unregister_filter("blue_boost") is True
    with pytest.raises(ValidationError):
        config.InferenceConfig(
            classifier=config.ModelConfig(
                backbone=constants.ModelBackbone.MOBILENET_V3_SMALL, num_classes=2, weights=None
            ),
            classifier_preprocessing=preproc,
            active_filters=["blue_boost"],
        )


def test_registry_validation_and_error_paths() -> None:
    """Registry validates empty names, non-callable builders/filters, and non-nn.Module returns."""

    from vision_trains.core.inference.filters import resolve_filter_name  # pylint: disable=import-outside-toplevel

    with pytest.raises(ValueError):
        registry.register_classifier("   ", builder=lambda num_classes: _TinyConvNet(num_classes))
    with pytest.raises(TypeError):
        registry.register_classifier("bad_fn", builder="not_callable")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        registry.register_filter("bad_filter", fn="not_callable")  # type: ignore[arg-type]

    registry.register_classifier("returns_int", builder=lambda num_classes: 123)  # type: ignore[arg-type,return-value]
    assert registry.get_backbone_builder("returns_int") is not None
    assert "returns_int" in registry.list_custom_backbones()
    with pytest.raises(TypeError, match="nn.Module"):
        initialize_classifier(config.ModelConfig(backbone="returns_int", num_classes=2, weights=None))

    assert registry.is_registered_filter("definitely_unknown_filter") is False
    with pytest.raises(ValueError, match="Unknown frame filter"):
        resolve_filter_name("definitely_unknown_filter")
