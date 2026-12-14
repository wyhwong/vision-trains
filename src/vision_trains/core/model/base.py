"""Shared LightningModule base class providing common optimizer and scheduler setup."""

from abc import ABC, abstractmethod
from typing import Any, Iterator

import lightning as pl
import torch

import vision_trains.core.model.utils
from vision_trains.data_structures import configs as config
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


class BaseVisionLightningModule(pl.LightningModule, ABC):
    """Shared base LightningModule for classifiers and detectors."""

    def __init__(self) -> None:
        super().__init__()
        self._optimizers: list[torch.optim.Optimizer] | None = None
        self._schedulers: list[torch.optim.lr_scheduler.LRScheduler] | None = None

    @abstractmethod
    def _trainable_parameters(self) -> Iterator[Any]:
        """Return trainable parameters of the wrapped PyTorch model."""

    def training_setup(
        self,
        num_epochs: int,
        optimizer_config: config.OptimizerConfig,
        scheduler_config: config.SchedulerConfig,
        input_sample: torch.Tensor | None = None,
    ) -> None:
        """Configure optimizers, LR schedulers, and optional example input tensor."""

        local_logger.info(
            "Setting up %s training with num_epochs: %d, optimizer_config: %s, scheduler_config: %s",
            self.__class__.__name__,
            num_epochs,
            optimizer_config,
            scheduler_config,
        )

        self._optimizers = [
            vision_trains.core.model.utils.initialize_optimizer(
                params=self._trainable_parameters(),
                optimizer_config=optimizer_config,
            )
        ]
        self._schedulers = [
            vision_trains.core.model.utils.initialize_scheduler(
                optimizer=optim,
                scheduler_config=scheduler_config,
                num_epochs=num_epochs,
            )
            for optim in self._optimizers
        ]

        if input_sample is not None:
            self.example_input_array = input_sample

    def configure_optimizers(self):
        """Return Lightning optimizer & step-level LR scheduler configuration."""

        if self._optimizers is None or self._schedulers is None:
            raise RuntimeError("training_setup() must be called before configure_optimizers().")

        return tuple(
            [
                {
                    "optimizer": optim,
                    "lr_scheduler": {"scheduler": sched, "interval": "step", "frequency": 1},
                }
                for optim, sched in zip(self._optimizers, self._schedulers)
            ]
        )
