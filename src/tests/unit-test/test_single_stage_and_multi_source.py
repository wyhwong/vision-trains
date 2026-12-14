"""Tests for single-stage (detector-only / classifier-only) and multi-source deployment."""

from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from vision_trains import constants, registry
from vision_trains.core.inference.pipeline import InferencePipeline, _format_overlay_caption
from vision_trains.core.inference.server import InferenceRuntime, run_headless_inference
from vision_trains.core.inference.stream import ImageDirectoryStreamReader, create_stream_reader
from vision_trains.core.inference.viewer import compose_multi_source_grid
from vision_trains.data_structures import configs as config
from vision_trains.routers import create_inference_app


class _StubClassifier(nn.Module):
    def __init__(self, num_classes: int = 3) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dummy = nn.Linear(1, 1)
        self.last_input: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_input = x.detach().cpu()
        bsz = x.shape[0]
        logits = torch.full((bsz, self.num_classes), -2.0, device=x.device)
        logits[:, 0] = 3.0
        return logits


class _StubDetector(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.dummy = nn.Linear(1, 1)

    def forward(self, images: list[torch.Tensor], targets=None):  # type: ignore[no-untyped-def]
        if targets is not None:
            return {"loss_stub": torch.tensor(0.0)}
        return [
            {
                "boxes": torch.tensor([[8.0, 8.0, 48.0, 48.0]], dtype=torch.float32),
                "labels": torch.tensor([1], dtype=torch.long),
                "scores": torch.tensor([0.92], dtype=torch.float32),
            }
            for _ in images
        ]


@pytest.fixture(autouse=True)
def _register_stubs():
    registry.register_classifier("stub_cls", builder=lambda num_classes: _StubClassifier(num_classes), overwrite=True)
    registry.register_detector("stub_det", builder=lambda num_classes: _StubDetector(num_classes), overwrite=True)
    yield
    registry.unregister_backbone("stub_cls")
    registry.unregister_backbone("stub_det")


def _preproc() -> config.PreprocessingConfig:
    return config.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5],
        std=[0.25, 0.25, 0.25],
        resize_config=config.ResizeConfig(width=64, height=64),
    )


def _write_image_dir(folder: Path, count: int, color: tuple[int, int, int]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for idx in range(count):
        arr = np.full((64, 64, 3), color, dtype=np.uint8)
        Image.fromarray(arr).save(folder / f"frame_{idx:02d}.png")
    return folder


def test_single_stage_and_two_stage_cropping_vs_full_frame() -> None:
    """Verify all 4 deployment modes: detector (class-mapped), detector (object-only),
    two-stage (detector + classifier override), and classifier-only (full frame).
    """

    # Distinct background (BGR=10) vs detected object region [8:48, 8:48] (BGR=220)
    frame = np.full((64, 64, 3), 10, dtype=np.uint8)
    frame[8:48, 8:48] = 220

    # 1. Detector-only (class-mapped): final label comes from detector
    det_cfg = config.InferenceConfig(
        detector=config.ModelConfig(backbone="stub_det", num_classes=2, weights=None),
        detector_preprocessing=_preproc(),
        detector_labels={1: "box"},
        device="cpu",
    )
    det_pipe = InferencePipeline(det_cfg)
    assert det_pipe.deployment_mode == "detector_only"
    det_res = det_pipe.process_frame(frame)
    assert len(det_res.detections) == 1
    det_item = det_res.detections[0]
    assert det_item.det_label == "box"
    assert det_item.cls_class_id is None
    assert det_item.cls_label is None
    assert det_item.label == "box"
    assert det_item.to_schema().label == "box"
    assert "box" in _format_overlay_caption(det_item)
    assert det_pipe.get_settings()["classifier_backbone"] is None

    # 2. Detector-only (object-only mapping {'object': 0} and default num_classes=1)
    obj_det_cfg = config.InferenceConfig(
        detector=config.ModelConfig(backbone="stub_det", num_classes=1, weights=None),
        detector_preprocessing=_preproc(),
        detector_labels={0: "object"},
        device="cpu",
    )
    obj_det_item = InferencePipeline(obj_det_cfg).process_frame(frame).detections[0]
    assert obj_det_item.det_label == "object"
    assert obj_det_item.label == "object"
    assert "object" in _format_overlay_caption(obj_det_item)

    obj_det_default_cfg = config.InferenceConfig(
        detector=config.ModelConfig(backbone="stub_det", num_classes=1, weights=None),
        detector_preprocessing=_preproc(),
        device="cpu",
    )
    assert InferencePipeline(obj_det_default_cfg).process_frame(frame).detections[0].label == "object"

    # 3. Classifier-only: classifies the full image without cropping
    cls_preproc = config.PreprocessingConfig(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        resize_config=config.ResizeConfig(width=32, height=32),
    )
    cls_cfg = config.InferenceConfig(
        classifier=config.ModelConfig(backbone="stub_cls", num_classes=3, weights=None),
        classifier_preprocessing=cls_preproc,
        classifier_labels={0: "day", 1: "rain", 2: "clear"},
        device="cpu",
    )
    cls_pipe = InferencePipeline(cls_cfg)
    assert cls_pipe.deployment_mode == "classifier_only"
    cls_res = cls_pipe.process_frame(frame)
    assert len(cls_res.detections) == 1
    cls_item = cls_res.detections[0]
    assert cls_item.bbox == [0, 0, 64, 64]
    assert cls_item.det_class_id is None
    assert cls_item.cls_label == "day"
    assert cls_item.label == "day"
    assert cls_item.cls_score is not None and cls_item.cls_score > 0.9
    full_input = cls_pipe._classifier._classifier.last_input  # pylint: disable=protected-access
    assert full_input is not None and full_input.shape == (1, 3, 32, 32)
    # Full image includes the dark border (pixel ~10/255 = 0.04)
    assert float(full_input[0, 0, 0, 0]) < 0.1

    # 4. Two-stage (object-only detector + classifier): crops ROI, resizes, and classifier overrides detector label
    two_cfg = config.InferenceConfig(
        detector=config.ModelConfig(backbone="stub_det", num_classes=1, weights=None),
        classifier=config.ModelConfig(backbone="stub_cls", num_classes=3, weights=None),
        detector_preprocessing=_preproc(),
        classifier_preprocessing=cls_preproc,
        detector_labels={0: "object"},
        classifier_labels={0: "day", 1: "rain", 2: "clear"},
        device="cpu",
    )
    two_pipe = InferencePipeline(two_cfg)
    assert two_pipe.deployment_mode == "two_stage"
    two_res = two_pipe.process_frame(frame)
    assert len(two_res.detections) == 1
    two_item = two_res.detections[0]
    assert two_item.bbox == [8, 8, 48, 48]
    assert two_item.det_label == "object"
    assert two_item.cls_label == "day"
    # Final label & overlay caption use classifier label, overriding detector label
    assert two_item.label == "day"
    assert two_item.to_schema().label == "day"
    caption = _format_overlay_caption(two_item)
    assert "day" in caption and "object" not in caption
    crop_input = two_pipe._classifier._classifier.last_input  # pylint: disable=protected-access
    assert crop_input is not None and crop_input.shape == (1, 3, 32, 32)
    # Cropped region is uniformly bright (pixel ~220/255 = 0.86) with no dark border
    assert float(crop_input.min()) > 0.8


def test_image_directory_reader_and_multi_source_runtime(tmp_path: Path) -> None:
    """Multi-source runtime processes multiple image folders with independent trackers, grid tiling, and FastAPI."""

    dir_a = _write_image_dir(tmp_path / "cam_a", count=2, color=(50, 100, 150))
    dir_b = _write_image_dir(tmp_path / "cam_b", count=2, color=(150, 100, 50))

    reader = create_stream_reader(str(dir_a), loop_media=False)
    assert isinstance(reader, ImageDirectoryStreamReader)
    reader.start()
    assert reader.read() is not None
    assert reader.read() is not None
    assert reader.read() is None
    assert reader.exhausted is True

    # Looping reader wraps cleanly
    loop_reader = create_stream_reader(str(dir_a), loop_media=True).start()
    for _ in range(4):
        assert loop_reader.read() is not None
    assert loop_reader.exhausted is False

    # Multi-source headless loop exits gracefully once finite folders finish
    multi_cfg = config.InferenceConfig(
        detector=config.ModelConfig(backbone="stub_det", num_classes=2, weights=None),
        detector_preprocessing=_preproc(),
        detector_labels={1: "person"},
        sources=[str(dir_a), str(dir_b)],
        loop_media=False,
        device="cpu",
        headless=True,
        enable_query_endpoints=False,
    )
    snapshots = run_headless_inference(inference_config=multi_cfg)
    assert len(snapshots) == 4  # 2 frames x 2 sources

    # Multi-source grid composition
    grid = compose_multi_source_grid(
        {
            "cam_a": np.zeros((64, 64, 3), dtype=np.uint8),
            "cam_b": np.zeros((64, 64, 3), dtype=np.uint8),
        },
        tile_size=(80, 60),
    )
    assert grid.shape == (60, 160, 3)

    # Multi-source FastAPI query endpoints (/api/v1/inference/sources & ?source=...)
    api_cfg = multi_cfg.model_copy(update={"loop_media": True, "enable_query_endpoints": True})
    runtime = InferenceRuntime(inference_config=api_cfg)
    runtime.start(run_background_worker=False)
    try:
        app = create_inference_app(inference_config=api_cfg, runtime=runtime)
        with TestClient(app) as client:
            resp_all = client.get("/api/v1/inference/sources?fresh=true")
            assert resp_all.status_code == 200
            payload = resp_all.json()
            assert payload["num_sources"] == 2
            assert len(payload["sources"]) == 2

            first_key = next(iter(payload["sources"]))
            resp_one = client.get(f"/api/v1/inference?source={first_key}")
            assert resp_one.status_code == 200
            assert resp_one.json()["num_detections"] == 1

            resp_missing = client.get("/api/v1/inference?source=nonexistent")
            assert resp_missing.status_code == 404
    finally:
        runtime.stop()
