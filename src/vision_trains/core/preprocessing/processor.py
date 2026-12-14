import os
from typing import Any

import numpy as np
import torch
import torchvision
from torchvision.transforms import v2

from vision_trains import constants
from vision_trains.core.preprocessing.augmentation import get_color_transforms, get_spatial_transforms
from vision_trains.core.preprocessing.resize_and_padding import get_resize_and_padding_transforms
from vision_trains.data_structures import configs as config
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


class Preprocessor:
    """Class to preprocess input data for classification and object detection."""

    def __init__(
        self,
        preprocessing_config: config.PreprocessingConfig,
        task: constants.TaskType = constants.TaskType.CLASSIFICATION,
    ) -> None:
        """Initialize the Preprocessor object.

        Args:
            preprocessing_config (config.PreprocessingConfig): The preprocessing configuration.
            task (constants.TaskType): The task type (classification or detection).
        """

        local_logger.info("Initializing Preprocessor with config: %s (task=%s)", preprocessing_config, task)

        self._task = task
        self._mean = np.array(preprocessing_config.mean)
        self._std = np.array(preprocessing_config.std)

        self._spatial_config = preprocessing_config.spatial_config
        self._color_config = preprocessing_config.color_config
        self._resize_config = preprocessing_config.resize_config

        self._denormalizer = v2.Normalize(
            mean=(-1 * self._mean / self._std).tolist(),
            std=(1 / self._std).tolist(),
        )

        self._construct_transforms()

    @property
    def mean(self) -> list[float]:
        """Return channel mean values."""

        return self._mean.tolist()

    @property
    def std(self) -> list[float]:
        """Return channel standard deviation values."""

        return self._std.tolist()

    def _construct_transforms(self) -> None:
        """Construct the data transforms."""

        self._to_float_tensor = [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
        self._normalization = self._to_float_tensor + [
            v2.Normalize(mean=self._mean.tolist(), std=self._std.tolist()),
        ]

        self._spatial_augmentation = []
        if self._spatial_config:
            self._spatial_augmentation = get_spatial_transforms(
                width=self._resize_config.width,
                height=self._resize_config.height,
                hflip_prob=self._spatial_config.hflip_prob,
                vflip_prob=self._spatial_config.vflip_prob,
                max_rotate_in_degree=self._spatial_config.max_rotate_in_degree,
                allow_center_crop=self._spatial_config.allow_center_crop,
                allow_random_crop=self._spatial_config.allow_random_crop,
            )

        self._color_augmentation = []
        if self._color_config:
            self._color_augmentation = get_color_transforms(
                allow_gray_scale=self._color_config.allow_gray_scale,
                allow_random_color=self._color_config.allow_random_color,
            )

        self._resize_and_padding = get_resize_and_padding_transforms(
            width=self._resize_config.width,
            height=self._resize_config.height,
            interpolation=self._resize_config.interpolation,
            padding=self._resize_config.padding,
            maintain_aspect_ratio=self._resize_config.maintain_aspect_ratio,
        )

    def __call__(self, image: Any, is_augmented: bool) -> Any:
        """Preprocess the input image.

        Args:
            image (Any): The input image (PIL Image, ndarray, or tensor).
            is_augmented (bool): Whether to apply training augmentations.

        Returns:
            Any: The preprocessed image tensor.
        """

        transforms = self.get_training_transforms() if is_augmented else self.get_validation_transforms()
        return transforms(image)

    def denormalize(self, image: torch.Tensor) -> torch.Tensor:
        """Denormalize the input image.

        Args:
            image (torch.Tensor): The normalized input image tensor.

        Returns:
            torch.Tensor: The denormalized image tensor.
        """

        return self._denormalizer(image)

    def get_training_transforms(self) -> v2.Compose:
        """Get the training transforms.

        Returns:
            v2.Compose: The training transforms.
        """

        if self._task is constants.TaskType.DETECTION:
            # TorchVision detectors apply mean/std normalization internally via GeneralizedRCNNTransform.
            return v2.Compose(
                [v2.ToImage()]
                + self._spatial_augmentation
                + self._color_augmentation
                + [v2.ToDtype(torch.float32, scale=True)]
                + self._resize_and_padding
                + [v2.SanitizeBoundingBoxes()]
            )

        return v2.Compose(
            self._spatial_augmentation + self._color_augmentation + self._normalization + self._resize_and_padding
        )

    def get_validation_transforms(self) -> v2.Compose:
        """Get the validation transforms.

        Returns:
            v2.Compose: The validation transforms.
        """

        if self._task is constants.TaskType.DETECTION:
            return v2.Compose(self._to_float_tensor + self._resize_and_padding + [v2.SanitizeBoundingBoxes()])

        return v2.Compose(self._normalization + self._resize_and_padding)

    def get_inference_transforms(self) -> v2.Compose:
        """Get transforms for single-image inference (without ground-truth targets).

        Returns:
            v2.Compose: The inference transforms.
        """

        if self._task is constants.TaskType.DETECTION:
            return v2.Compose(self._to_float_tensor + self._resize_and_padding)

        return self.get_validation_transforms()

    def get_example_array(self) -> torch.Tensor:
        """Get an example array.

        Returns:
            torch.Tensor: The example array.
        """

        return torch.rand(1, 3, self._resize_config.height, self._resize_config.width)

    @staticmethod
    def compute_mean_and_std(dirpath: str) -> dict[str, list[float]]:
        """Compute the per-channel mean and standard deviation of a classification or detection dataset.

        Supports both ``ImageFolder`` classification directories and COCO-style detection
        directories containing ``annotations.json``.

        Args:
            dirpath (str): The directory path.

        Returns:
            dict[str, list[float]]: Dictionary with ``"mean"`` and ``"std"`` keys.
        """

        to_tensor = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])

        if os.path.isfile(os.path.join(dirpath, "annotations.json")):
            from vision_trains.core.loading.detection import (  # pylint: disable=import-outside-toplevel
                CocoDetectionDataset,
            )

            dataset: torch.utils.data.Dataset = CocoDetectionDataset(root=dirpath, transforms=to_tensor)
        else:
            dataset = torchvision.datasets.ImageFolder(root=dirpath, transform=to_tensor)

        dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
        mean, std = torch.zeros(3), torch.zeros(3)

        for images, _ in dataloader:
            mean += images.mean(dim=[0, 2, 3])
            std += images.std(dim=[0, 2, 3])

        mean /= len(dataloader)
        std /= len(dataloader)

        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
        }
