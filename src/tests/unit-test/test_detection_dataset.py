import os
from pathlib import Path

import pytest
import torch

from vision_trains import constants
from vision_trains.core.loading import CocoDetectionDataset, DetectionDataloader
from vision_trains.core.preprocessing import Preprocessor
from vision_trains.data_structures import configs as config


@pytest.fixture(name="detection_dataset_path")
def detection_dataset_path_fixture() -> str:
    """Return the path to the small COCO detection test dataset."""

    return f"{os.path.dirname(os.path.dirname(__file__))}/test_detection_dataset"


def test_coco_detection_dataset_loading(detection_dataset_path: str) -> None:
    """Test loading images and COCO bounding-box targets."""

    preprocessor = Preprocessor(
        preprocessing_config=config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(width=64, height=64),
        ),
        task=constants.TaskType.DETECTION,
    )
    dataset = CocoDetectionDataset(
        root=detection_dataset_path,
        transforms=preprocessor.get_validation_transforms(),
    )

    assert len(dataset) == 10
    assert dataset.class_to_idx == {"cat": 1, "dog": 2}

    image, target = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 64, 64)
    assert image.dtype == torch.float32
    assert target["boxes"].shape == (2, 4)
    # Resized from 128x128 to 64x64 -> boxes scaled by 0.5
    assert torch.allclose(target["boxes"][0], torch.tensor([6.0, 8.0, 30.0, 32.0]), atol=1e-4)
    assert target["labels"].tolist() == [1, 2]


def test_detection_preprocessing_with_aspect_ratio_padding(detection_dataset_path: str) -> None:
    """Test detection ResizeAndPadding transforms both images and bounding boxes."""

    preprocessor = Preprocessor(
        preprocessing_config=config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(
                width=128,
                height=256,
                padding=constants.PaddingType.CENTER,
                maintain_aspect_ratio=True,
            ),
            spatial_config=config.SpatialTransformConfig(hflip_prob=0.5, vflip_prob=0.0),
            color_config=config.ColorTransformConfig(allow_gray_scale=False, allow_random_color=True),
        ),
        task=constants.TaskType.DETECTION,
    )
    dataset = CocoDetectionDataset(
        root=detection_dataset_path,
        transforms=preprocessor.get_validation_transforms(),
    )
    image, target = dataset[0]
    assert image.shape == (3, 256, 128)
    # 128x128 padded vertically to 256x128 with CENTER padding shifts y by +64
    assert torch.allclose(target["boxes"][0], torch.tensor([12.0, 80.0, 60.0, 128.0]), atol=1e-4)


def test_detection_dataloader_batching(detection_dataset_path: str) -> None:
    """Test DetectionDataloader produces (list[Tensor], list[dict]) batches."""

    preprocessor = Preprocessor(
        preprocessing_config=config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(width=128, height=128),
        ),
        task=constants.TaskType.DETECTION,
    )
    dm = DetectionDataloader(
        dataloader_config=config.DataloaderConfig(batch_size=4, num_workers=0),
        transforms={
            constants.Phase.TRAINING: preprocessor.get_training_transforms(),
            constants.Phase.VALIDATION: preprocessor.get_validation_transforms(),
            constants.Phase.TESTING: preprocessor.get_validation_transforms(),
        },
    )
    dm.setup_for_training(trainset_dir=detection_dataset_path, valset_dir=detection_dataset_path)

    images, targets = next(iter(dm.train_dataloader()))
    assert isinstance(images, list)
    assert isinstance(targets, list)
    assert len(images) == 4
    assert len(targets) == 4
    assert all(img.shape == (3, 128, 128) for img in images)
    assert all("boxes" in t and "labels" in t for t in targets)


def test_coco_dataset_and_preprocessor_edge_cases(tmp_path: Path) -> None:
    """Cover missing annotations, root-level image fallback, degenerate/empty boxes, and Preprocessor.__call__."""

    import json  # pylint: disable=import-outside-toplevel

    import numpy as np  # pylint: disable=import-outside-toplevel
    from PIL import Image  # pylint: disable=import-outside-toplevel

    from vision_trains.core.preprocessing.resize_and_padding import (  # pylint: disable=import-outside-toplevel
        compute_resize_and_pad,
    )

    # Missing annotations.json
    with pytest.raises(FileNotFoundError):
        CocoDetectionDataset(root=str(tmp_path))

    # Dataset with root-level image, degenerate box, out-of-bounds box, unknown category, and empty-box image
    Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8)).save(tmp_path / "root_img.png")
    Image.fromarray(np.full((32, 32, 3), 50, dtype=np.uint8)).save(tmp_path / "empty_img.png")
    coco = {
        "images": [
            {"id": 1, "file_name": "root_img.png", "width": 32, "height": 32},
            {"id": 2, "file_name": "empty_img.png", "width": 32, "height": 32},
            {"id": 3, "file_name": "missing.png", "width": 32, "height": 32},
        ],
        "categories": [{"id": 10, "name": "obj"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 10, "bbox": [2, 2, 0, 10]},  # degenerate w=0
            {"id": 2, "image_id": 1, "category_id": 10, "bbox": [40, 40, 5, 5]},  # outside image
            {"id": 3, "image_id": 1, "category_id": 999, "bbox": [2, 2, 10, 10]},  # unknown cat
            {"id": 4, "image_id": 1, "category_id": 10, "bbox": [2, 2, 10, 10]},  # valid
        ],
    }
    (tmp_path / "annotations.json").write_text(json.dumps(coco), encoding="utf-8")

    ds = CocoDetectionDataset(root=str(tmp_path))
    _, tgt0 = ds[0]
    assert tgt0["boxes"].shape == (1, 4)
    _, tgt1 = ds[1]
    assert tgt1["boxes"].shape == (0, 4)
    with pytest.raises(FileNotFoundError):
        _ = ds[2]

    # DetectionDataloader error paths and test_dataloader
    dm = DetectionDataloader(dataloader_config=config.DataloaderConfig(batch_size=1))
    with pytest.raises(ValueError):
        dm.train_dataloader()
    with pytest.raises(ValueError):
        dm.val_dataloader()
    assert dm.test_dataloader() is None
    dm.setup_for_training(str(tmp_path), str(tmp_path), test_dir=str(tmp_path))
    assert dm.test_dataloader() is not None

    # Preprocessor.__call__ with grayscale + compute_resize_and_pad invalid padding
    pre = Preprocessor(
        preprocessing_config=config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(
                width=32, height=16, padding=constants.PaddingType.CENTER, maintain_aspect_ratio=True
            ),
            color_config=config.ColorTransformConfig(allow_gray_scale=True, allow_random_color=False),
        )
    )
    img_t = pre(Image.fromarray(np.full((48, 32, 3), 120, dtype=np.uint8)), is_augmented=True)
    assert img_t.shape == (3, 16, 32)
    with pytest.raises(ValueError):
        compute_resize_and_pad(32, 32, 32, 32, padding=None)


def test_ignore_dataset_mapping_object_only_detection(detection_dataset_path: str) -> None:
    """Verify ignore_dataset_mapping collapses all COCO classes into {'object': 0} and validates PipelineConfig."""

    # 1. Dataset mapping and target tensor labels
    ds = CocoDetectionDataset(root=detection_dataset_path, ignore_dataset_mapping=True)
    assert ds.class_to_idx == {"object": 0}
    assert DetectionDataloader.get_output_mapping(detection_dataset_path, ignore_dataset_mapping=True) == {"object": 0}

    _, target = ds[0]
    assert target["boxes"].shape == (2, 4)
    # Both 'cat' and 'dog' annotations collapse into the single TorchVision foreground class 1 ('object')
    assert target["labels"].tolist() == [1, 1]

    # 2. DetectionDataloader propagates dataloader.ignore_dataset_mapping
    preprocessor = Preprocessor(
        preprocessing_config=config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(width=64, height=64),
        ),
        task=constants.TaskType.DETECTION,
    )
    dm = DetectionDataloader(
        dataloader_config=config.DataloaderConfig(batch_size=2, num_workers=0, ignore_dataset_mapping=True),
        transforms={
            constants.Phase.TRAINING: preprocessor.get_validation_transforms(),
            constants.Phase.VALIDATION: preprocessor.get_validation_transforms(),
            constants.Phase.TESTING: preprocessor.get_validation_transforms(),
        },
    )
    dm.setup_for_training(trainset_dir=detection_dataset_path, valset_dir=detection_dataset_path)
    _, batch_targets = next(iter(dm.train_dataloader()))
    assert all(set(t["labels"].tolist()).issubset({1}) for t in batch_targets)

    # 3. PipelineConfig validation rules
    preproc = config.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25], resize_config=config.ResizeConfig(width=64, height=64)
    )
    dl_obj = config.DataloaderConfig(batch_size=2, num_workers=0, ignore_dataset_mapping=True)
    train_cfg = config.TrainingConfig(
        name="obj_only",
        num_epochs=1,
        device="cpu",
        trainset_dir=detection_dataset_path,
        valset_dir=detection_dataset_path,
        optimizer=config.OptimizerConfig(name=constants.OptimizerType.ADAM, lr=1e-4),
        scheduler=config.SchedulerConfig(name=constants.SchedulerType.COSINE, lr_min=1e-5),
    )
    eval_cfg_ok = config.EvaluationConfig(
        name="obj_only",
        evalset_dir=detection_dataset_path,
        device="cpu",
        models=[
            config.ModelConfig(
                backbone=constants.ModelBackbone.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN,
                num_classes=1,
                weights=None,
            )
        ],
    )
    # Valid: detection + num_classes=1
    valid_pipe = config.PipelineConfig(
        task=constants.TaskType.DETECTION,
        enable_training=True,
        enable_evaluation=True,
        preprocessing=preproc,
        dataloader=dl_obj,
        model=config.ModelConfig(
            backbone=constants.ModelBackbone.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN,
            num_classes=1,
            weights=None,
        ),
        training=train_cfg,
        evaluation=eval_cfg_ok,
    )
    assert valid_pipe.dataloader.ignore_dataset_mapping is True

    # Invalid: num_classes != 1 when ignore_dataset_mapping=True
    with pytest.raises(ValueError, match="num_classes must be 1"):
        config.PipelineConfig(
            task=constants.TaskType.DETECTION,
            enable_training=True,
            enable_evaluation=False,
            preprocessing=preproc,
            dataloader=dl_obj,
            model=config.ModelConfig(
                backbone=constants.ModelBackbone.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN,
                num_classes=2,
                weights=None,
            ),
            training=train_cfg,
        )

    # Invalid: ignore_dataset_mapping=True on classification task
    with pytest.raises(ValueError, match="only supported for detection tasks"):
        config.PipelineConfig(
            task=constants.TaskType.CLASSIFICATION,
            enable_training=True,
            enable_evaluation=False,
            preprocessing=preproc,
            dataloader=dl_obj,
            model=config.ModelConfig(backbone=constants.ModelBackbone.RESNET18, num_classes=1, weights=None),
            training=train_cfg,
        )
