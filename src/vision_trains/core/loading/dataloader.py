from typing import Callable

import numpy as np
import torchvision.datasets as datasets
from torch.utils.data import DataLoader, WeightedRandomSampler

from vision_trains.constants import Phase
from vision_trains.core.loading.base import BaseVisionDataloader
from vision_trains.data_structures import DataloaderConfig
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


class ImageDataloader(BaseVisionDataloader):
    """Class to handle image classification dataloaders."""

    def __init__(
        self,
        dataloader_config: DataloaderConfig,
        transforms: dict[Phase, Callable | None] | None = None,
    ) -> None:
        """Initialize the ImageDataloader object."""

        super().__init__(dataloader_config=dataloader_config, transforms=transforms)
        local_logger.info("Initializing ImageDataloader with config: %s", dataloader_config)
        self._use_weighted_sampler = dataloader_config.use_weighted_sampler

    def _build_dataset(self, root: str, transform: Callable | None) -> datasets.ImageFolder:
        """Build a torchvision ImageFolder dataset."""

        return datasets.ImageFolder(root=root, transform=transform)

    @staticmethod
    def _build_weighted_sampler(dataset: datasets.ImageFolder) -> WeightedRandomSampler:
        """Construct an inverse-frequency WeightedRandomSampler for imbalanced datasets."""

        targets = np.array(dataset.targets, dtype=np.int64)
        num_classes = len(dataset.classes)
        counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
        inv_freq = np.where(counts > 0, len(targets) / np.maximum(counts, 1.0), 0.0)
        sample_weights = [float(inv_freq[t]) for t in targets.tolist()]

        return WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    def compute_class_weights(self) -> list[float]:
        """Compute balanced inverse-frequency class weights from the training dataset."""

        if not self._trainset_dir:
            raise ValueError("trainset_dir is not set.")
        dataset = self._build_dataset(root=self._trainset_dir, transform=None)

        targets = np.array(dataset.targets, dtype=np.int64)
        num_classes = len(dataset.classes)
        counts = np.bincount(targets, minlength=num_classes).astype(np.float64)
        weights = np.where(counts > 0, len(targets) / (num_classes * np.maximum(counts, 1.0)), 1.0)
        return [float(w) for w in weights.tolist()]

    def train_dataloader(self) -> DataLoader:
        """Get the training dataloader (using WeightedRandomSampler when configured)."""

        if not self._trainset_dir:
            raise ValueError("trainset_dir is not set.")

        dataset = self._build_dataset(root=self._trainset_dir, transform=self._transforms[Phase.TRAINING])
        sampler = self._build_weighted_sampler(dataset) if self._use_weighted_sampler else None
        return self._make_loader(dataset=dataset, shuffle=True, sampler=sampler)

    @staticmethod
    def get_output_mapping(dirpath: str) -> dict[str, int]:
        """Get the output mapping for the dataset."""

        dataset = datasets.ImageFolder(root=dirpath)
        mapping = dataset.class_to_idx

        local_logger.info("Output mapping: %s", mapping)
        return mapping
