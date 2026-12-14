from types import SimpleNamespace

import pytest
import torch

from vision_trains.constants import OptimizerType
from vision_trains.core.model.utils import initialize_optimizer
from vision_trains.data_structures.configs import OptimizerConfig


@pytest.mark.parametrize(
    "opt_type,expected_cls",
    [
        (OptimizerType.SGD, torch.optim.SGD),
        (OptimizerType.RMSPROP, torch.optim.RMSprop),
        (OptimizerType.ADAM, torch.optim.Adam),
        (OptimizerType.ADAMW, torch.optim.AdamW),
    ],
)
def test_initialize_optimizer_supported_types(opt_type: OptimizerType, expected_cls: type) -> None:
    """Every supported OptimizerType initializes the expected PyTorch optimizer."""

    model_params = torch.nn.Linear(2, 2).parameters()
    optimizer_config = OptimizerConfig(name=opt_type, lr=0.07, weight_decay=0.004)
    optimizer = initialize_optimizer(model_params, optimizer_config)
    assert isinstance(optimizer, expected_cls)
    assert optimizer.defaults["lr"] == optimizer_config.lr
    assert optimizer.defaults["weight_decay"] == optimizer_config.weight_decay


def test_initialize_optimizer_invalid_type_raises() -> None:
    """Unknown optimizer enum values raise ValueError."""

    fake_cfg = SimpleNamespace(name="unknown", lr=0.01, momentum=None, weight_decay=None, alpha=None, betas=None)
    with pytest.raises(ValueError, match="Invalid optimizer type"):
        initialize_optimizer(torch.nn.Linear(2, 2).parameters(), fake_cfg)  # type: ignore[arg-type]
