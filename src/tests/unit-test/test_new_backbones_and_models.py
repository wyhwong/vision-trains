import dataclasses
import inspect

import pytest
import torch
from pydantic import BaseModel

from vision_trains import data_structures
from vision_trains.constants import ModelBackbone
from vision_trains.core.model.utils import initialize_classifier
from vision_trains.data_structures.configs import ModelConfig


@pytest.mark.parametrize(
    "backbone,head_getter",
    [
        (ModelBackbone.RESNET18, lambda m: m.fc.out_features),
        (ModelBackbone.SHUFFLENET_V2_X0_5, lambda m: m.fc.out_features),
        (ModelBackbone.GOOGLENET, lambda m: m.fc.out_features),
        (ModelBackbone.MOBILENET_V3_SMALL, lambda m: m.classifier[-1].out_features),
        (ModelBackbone.EFFICIENTNET_B0, lambda m: m.classifier[-1].out_features),
        (ModelBackbone.SQUEEZENET1_0, lambda m: m.classifier[1].out_channels),
        (ModelBackbone.DENSENET121, lambda m: m.classifier.out_features),
        (ModelBackbone.VIT_B_32, lambda m: m.heads.head.out_features),
        (ModelBackbone.SWIN_T, lambda m: m.head.out_features),
    ],
)
def test_initialize_classifier_head_patterns_without_downloads(backbone: ModelBackbone, head_getter) -> None:
    """Verify every TorchVision classifier head pattern adapts cleanly to num_classes with weights=None."""

    model = initialize_classifier(ModelConfig(backbone=backbone, num_classes=3, weights=None))
    assert head_getter(model) == 3


def test_initialize_classifier_forward_pass() -> None:
    """Verify end-to-end forward output shape on a lightweight classifier without downloading weights."""

    model = initialize_classifier(ModelConfig(backbone=ModelBackbone.MOBILENET_V3_SMALL, num_classes=3, weights=None))
    model.eval()
    with torch.inference_mode():
        out = model(torch.rand(1, 3, 64, 64))
    assert out.shape == (1, 3)


def test_all_data_structures_inherit_from_pydantic_base_model() -> None:
    """Ensure package metadata exports cleanly and every data_structures class inherits from BaseModel."""

    import vision_trains  # pylint: disable=import-outside-toplevel

    assert isinstance(vision_trains.__version__, str) and len(vision_trains.__version__) > 0
    for symbol in vision_trains.__all__:
        assert hasattr(vision_trains, symbol)

    checked = 0
    for name in data_structures.__all__:
        obj = getattr(data_structures, name)
        if inspect.isclass(obj):
            assert not dataclasses.is_dataclass(obj), f"{name} should be a Pydantic BaseModel, not a dataclass"
            assert issubclass(obj, BaseModel), f"{name} must inherit from pydantic.BaseModel"
            checked += 1

    assert checked >= 18
