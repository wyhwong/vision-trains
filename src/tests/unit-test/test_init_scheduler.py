from types import SimpleNamespace

import pytest
import torch

from vision_trains.constants import SchedulerType
from vision_trains.core.model.utils import initialize_scheduler
from vision_trains.data_structures.configs import SchedulerConfig


@pytest.fixture(name="optimizer")
def optimizer_fixture() -> torch.optim.Optimizer:
    """Return a basic SGD optimizer."""

    return torch.optim.SGD(torch.nn.Linear(2, 2).parameters(), lr=0.1)


def test_initialize_scheduler_step(optimizer: torch.optim.Optimizer) -> None:
    """Test initialize_scheduler with StepLR."""

    c = SchedulerConfig(name=SchedulerType.STEP, step_size=1, gamma=0.1)
    scheduler = initialize_scheduler(optimizer, c, num_epochs=10)
    assert scheduler.step_size == c.step_size
    assert scheduler.gamma == c.gamma
    assert scheduler.base_lrs == [0.1]


def test_initialize_scheduler_cosine(optimizer: torch.optim.Optimizer) -> None:
    """Test initialize_scheduler with CosineAnnealingLR."""

    c = SchedulerConfig(name=SchedulerType.COSINE, lr_min=0.01)
    scheduler = initialize_scheduler(optimizer, c, num_epochs=10)
    assert scheduler.T_max == 10
    assert scheduler.eta_min == c.lr_min


def test_initialize_scheduler_invalid_type_raises(optimizer: torch.optim.Optimizer) -> None:
    """Unknown scheduler enum values raise ValueError."""

    fake_cfg = SimpleNamespace(name="unknown")
    with pytest.raises(ValueError, match="Invalid scheduler type"):
        initialize_scheduler(optimizer, fake_cfg, num_epochs=10)  # type: ignore[arg-type]
