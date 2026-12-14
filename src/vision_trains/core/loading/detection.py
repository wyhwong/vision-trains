import json
import os
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors

from vision_trains.constants import Phase
from vision_trains.core.loading.base import BaseVisionDataloader
from vision_trains.data_structures import DataloaderConfig
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]:
    """Collate function for variable-length object detection targets."""

    images, targets = zip(*batch)
    return list(images), list(targets)


class CocoDetectionDataset(Dataset):
    """Pure-Python COCO-format object detection dataset.

    Expected directory structure::

        dataset_dir/
        ├── annotations.json
        └── images/
            ├── image_001.jpg
            └── ...

    ``file_name`` entries in ``annotations.json`` are resolved relative to ``images/``
    first, falling back to ``dataset_dir`` directly.
    Category IDs are deterministically mapped to contiguous 1-indexed labels ``1..N``
    (reserving ``0`` for the background class as required by TorchVision detectors).
    """

    def __init__(
        self,
        root: str,
        transforms: Callable | None = None,
        ignore_dataset_mapping: bool = False,
    ) -> None:
        """Initialize the COCO detection dataset.

        Args:
            root (str): Root directory containing ``annotations.json`` and images.
            transforms (Callable | None): Optional ``torchvision.transforms.v2`` pipeline.
            ignore_dataset_mapping (bool): If ``True``, ignore COCO category IDs and collapse all
                annotations into a single ``{"object": 0}`` detection class (internally mapped to
                TorchVision foreground label ``1``, with ``0`` reserved for background).
        """

        super().__init__()
        self._root = root
        self._transforms = transforms
        self._ignore_dataset_mapping = bool(ignore_dataset_mapping)

        ann_path = os.path.join(root, "annotations.json")
        if not os.path.isfile(ann_path):
            raise FileNotFoundError(f"COCO annotations file not found: {ann_path}")

        with open(ann_path, mode="r", encoding="utf-8") as f:
            coco = json.load(f)

        self._images: list[dict[str, Any]] = coco.get("images", [])
        if self._ignore_dataset_mapping:
            self._cat_id_to_label: dict[int, int] = {}
            self.class_to_idx: dict[str, int] = {"object": 0}
        else:
            categories = sorted(coco.get("categories", []), key=lambda c: c["id"])
            # Reserve label 0 for background; map categories deterministically to 1..N
            self._cat_id_to_label = {cat["id"]: idx + 1 for idx, cat in enumerate(categories)}
            self.class_to_idx = {cat["name"]: idx + 1 for idx, cat in enumerate(categories)}

        self._anns_by_image: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in self._images}
        for ann in coco.get("annotations", []):
            img_id = ann["image_id"]
            if img_id in self._anns_by_image:
                self._anns_by_image[img_id].append(ann)

    def _resolve_image_path(self, file_name: str) -> str:
        """Resolve an image filename inside ``root/images/`` or ``root/``."""

        candidate = os.path.join(self._root, "images", file_name)
        if os.path.isfile(candidate):
            return candidate

        fallback = os.path.join(self._root, file_name)
        if os.path.isfile(fallback):
            return fallback

        raise FileNotFoundError(f"Image '{file_name}' not found under '{self._root}' or '{self._root}/images'")

    def __len__(self) -> int:
        """Return the number of images in the dataset."""

        return len(self._images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Load image and bounding-box targets at ``index``."""

        img_info = self._images[index]
        img_id = int(img_info["id"])
        img_path = self._resolve_image_path(img_info["file_name"])

        pil_image = Image.open(img_path).convert("RGB")
        width, height = pil_image.size

        boxes_list: list[list[float]] = []
        labels_list: list[int] = []
        iscrowd_list: list[int] = []

        for ann in self._anns_by_image.get(img_id, []):
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue
            x1 = max(0.0, float(x))
            y1 = max(0.0, float(y))
            x2 = min(float(width), float(x + w))
            y2 = min(float(height), float(y + h))
            if x2 <= x1 or y2 <= y1:
                continue
            if self._ignore_dataset_mapping:
                boxes_list.append([x1, y1, x2, y2])
                labels_list.append(1)
                iscrowd_list.append(int(ann.get("iscrowd", 0)))
                continue
            cat_id = ann["category_id"]
            if cat_id not in self._cat_id_to_label:
                continue
            boxes_list.append([x1, y1, x2, y2])
            labels_list.append(self._cat_id_to_label[cat_id])
            iscrowd_list.append(int(ann.get("iscrowd", 0)))

        if boxes_list:
            boxes_tensor = torch.tensor(boxes_list, dtype=torch.float32)
            labels_tensor = torch.tensor(labels_list, dtype=torch.int64)
            iscrowd_tensor = torch.tensor(iscrowd_list, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            iscrowd_tensor = torch.zeros((0,), dtype=torch.int64)

        image_tv = tv_tensors.Image(pil_image)
        target: dict[str, Any] = {
            "boxes": tv_tensors.BoundingBoxes(
                boxes_tensor,
                format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=(height, width),
            ),
            "labels": labels_tensor,
            "image_id": torch.tensor(img_id, dtype=torch.int64),
            "iscrowd": iscrowd_tensor,
        }

        if self._transforms is not None:
            image_tv, target = self._transforms(image_tv, target)

        image = image_tv.as_subclass(torch.Tensor) if isinstance(image_tv, tv_tensors.TVTensor) else image_tv
        boxes = target["boxes"]
        if isinstance(boxes, tv_tensors.TVTensor):
            boxes = boxes.as_subclass(torch.Tensor)
        boxes = boxes.to(dtype=torch.float32)

        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if boxes.numel() > 0 else torch.zeros((0,))
        target["boxes"] = boxes
        target["area"] = areas

        return image, target


class DetectionDataloader(BaseVisionDataloader):
    """LightningDataModule for COCO-format object detection datasets."""

    def __init__(
        self,
        dataloader_config: DataloaderConfig,
        transforms: dict[Phase, Callable | None] | None = None,
    ) -> None:
        """Initialize the DetectionDataloader object."""

        super().__init__(
            dataloader_config=dataloader_config,
            transforms=transforms,
            collate_fn=detection_collate_fn,
        )
        self._ignore_dataset_mapping = dataloader_config.ignore_dataset_mapping
        local_logger.info(
            "Initializing DetectionDataloader with config: %s (ignore_dataset_mapping=%s)",
            dataloader_config,
            self._ignore_dataset_mapping,
        )

    def _build_dataset(self, root: str, transform: Callable | None) -> CocoDetectionDataset:
        """Instantiate a CocoDetectionDataset for a split directory."""

        return CocoDetectionDataset(
            root=root,
            transforms=transform,
            ignore_dataset_mapping=self._ignore_dataset_mapping,
        )

    @staticmethod
    def get_output_mapping(dirpath: str, ignore_dataset_mapping: bool = False) -> dict[str, int]:
        """Get the class-name to label mapping for a COCO detection dataset."""

        dataset = CocoDetectionDataset(root=dirpath, ignore_dataset_mapping=ignore_dataset_mapping)
        mapping = dataset.class_to_idx

        local_logger.info("Detection output mapping: %s", mapping)
        return mapping
