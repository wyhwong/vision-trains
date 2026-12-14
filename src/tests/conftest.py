"""Shared pytest fixtures and lightweight helpers for the vision_trains test suite."""

import json
import os
import shutil
from pathlib import Path
from typing import Callable

import pytest

TESTS_DIR = Path(__file__).resolve().parent


@pytest.fixture(name="tests_dir")
def tests_dir_fixture() -> Path:
    """Return the root ``src/tests`` directory."""

    return TESTS_DIR


@pytest.fixture(name="make_mini_detection_dataset")
def make_mini_detection_dataset_fixture() -> Callable[[Path, int], str]:
    """Return a factory creating a tiny COCO detection subset inside ``tmp_path``."""

    src_dir = TESTS_DIR / "test_detection_dataset"

    def _factory(dst_dir: Path, max_images: int = 2) -> str:
        dst_images = dst_dir / "images"
        dst_images.mkdir(parents=True, exist_ok=True)
        with open(src_dir / "annotations.json", encoding="utf-8") as f:
            coco = json.load(f)

        images = coco["images"][:max_images]
        keep_ids = {img["id"] for img in images}
        anns = [ann for ann in coco["annotations"] if ann["image_id"] in keep_ids]

        for img in images:
            shutil.copy(os.path.join(src_dir, "images", img["file_name"]), dst_images / img["file_name"])

        with open(dst_dir / "annotations.json", "w", encoding="utf-8") as f:
            json.dump({"images": images, "annotations": anns, "categories": coco["categories"]}, f)

        return str(dst_dir)

    return _factory
