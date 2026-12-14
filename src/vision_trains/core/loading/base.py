"""Shared LightningDataModule base class for classification and object detection dataloaders."""

from abc import ABC, abstractmethod
from typing import Any, Callable

import lightning as pl
from torch.utils.data import DataLoader, Dataset

from vision_trains.constants import Phase
from vision_trains.data_structures import DataloaderConfig
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


class BaseVisionDataloader(pl.LightningDataModule, ABC):
    """Shared LightningDataModule managing train/val/test directories and DataLoader creation."""

    def __init__(
        self,
        dataloader_config: DataloaderConfig,
        transforms: dict[Phase, Callable | None] | None = None,
        collate_fn: Callable | None = None,
    ) -> None:
        super().__init__()
        self._batch_size = dataloader_config.batch_size
        self._num_workers = dataloader_config.num_workers
        self._transforms = transforms or {phase: None for phase in Phase}
        self._collate_fn = collate_fn

        self._trainset_dir: str | None = None
        self._valset_dir: str | None = None
        self._test_dir: str | None = None

    @abstractmethod
    def _build_dataset(self, root: str, transform: Callable | None) -> Dataset:
        """Instantiate the underlying PyTorch Dataset for a split directory."""

    def _make_loader(
        self,
        dataset: Dataset,
        *,
        shuffle: bool = False,
        sampler: Any = None,
    ) -> DataLoader:
        """Create a configured DataLoader with optional collate_fn and sampler."""

        kwargs: dict[str, Any] = {
            "dataset": dataset,
            "batch_size": self._batch_size,
            "num_workers": self._num_workers,
            "shuffle": shuffle if sampler is None else False,
        }
        if sampler is not None:
            kwargs["sampler"] = sampler
        if self._collate_fn is not None:
            kwargs["collate_fn"] = self._collate_fn
        return DataLoader(**kwargs)

    def setup_for_training(
        self,
        trainset_dir: str,
        valset_dir: str,
        test_dir: str | None = None,
    ) -> None:
        """Configure dataset directories for training, validation, and optional testing."""

        local_logger.info(
            "Setting up %s with trainset_dir: %s, valset_dir: %s, test_dir: %s",
            self.__class__.__name__,
            trainset_dir,
            valset_dir,
            test_dir,
        )
        self._trainset_dir = trainset_dir
        self._valset_dir = valset_dir
        self._test_dir = test_dir

    def train_dataloader(self) -> DataLoader:
        """Get the training dataloader."""

        if not self._trainset_dir:
            raise ValueError("trainset_dir is not set.")
        dataset = self._build_dataset(root=self._trainset_dir, transform=self._transforms[Phase.TRAINING])
        return self._make_loader(dataset=dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        """Get the validation dataloader."""

        if not self._valset_dir:
            raise ValueError("valset_dir is not set.")
        dataset = self._build_dataset(root=self._valset_dir, transform=self._transforms[Phase.VALIDATION])
        return self._make_loader(dataset=dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader | None:
        """Get the test dataloader, or ``None`` if ``testset_dir`` was not set."""

        if not self._test_dir:
            local_logger.info("testset_dir is not set. Return None.")
            return None
        dataset = self._build_dataset(root=self._test_dir, transform=self._transforms[Phase.TESTING])
        return self._make_loader(dataset=dataset, shuffle=False)

    def get_dataloader(self, dirpath: str, is_augmented: bool = False) -> DataLoader:
        """Get an evaluation/inference dataloader for a specific directory."""

        transform = self._transforms[Phase.TRAINING] if is_augmented else self._transforms[Phase.VALIDATION]
        dataset = self._build_dataset(root=dirpath, transform=transform)
        return self._make_loader(dataset=dataset, shuffle=False)
