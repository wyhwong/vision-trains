import os

import numpy as np
import pytest
import torch
from PIL import Image

from vision_trains import constants
from vision_trains.core.inference.pipeline import InferencePipeline, _rescale_box, resolve_device
from vision_trains.data_structures import configs as config
from vision_trains.utils.file import load_yml


@pytest.fixture(name="inference_cfg")
def inference_cfg_fixture() -> config.InferenceConfig:
    """Load the test inference YAML config."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    content = load_yml(f"{tests_dir}/test_data/inference_config.yml")
    return config.InferenceConfig(**content)


@pytest.fixture(name="sample_bgr_frame")
def sample_bgr_frame_fixture() -> np.ndarray:
    """Load a real BGR test frame from the detection dataset."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    rgb = np.array(Image.open(f"{tests_dir}/test_detection_dataset/images/sample_01.jpg").convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def test_resolve_device_cpu() -> None:
    """Test explicit device resolution."""

    assert resolve_device("cpu") == torch.device("cpu")
    assert isinstance(resolve_device("auto"), torch.device)


def test_rescale_box_with_center_padding() -> None:
    """Verify inverse rescaling accurately removes aspect-ratio padding."""

    resize_cfg = config.ResizeConfig(
        width=128,
        height=256,
        padding=constants.PaddingType.CENTER,
        maintain_aspect_ratio=True,
    )
    # 128x128 padded vertically to 256x128 has pad_top=64
    rescaled = _rescale_box([12.0, 80.0, 60.0, 128.0], resize_cfg, orig_h=128, orig_w=128)
    assert rescaled == [12, 16, 60, 64]


def test_inference_pipeline_two_stage_execution(
    inference_cfg: config.InferenceConfig,
    sample_bgr_frame: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run real DetectorModel + ClassifierModel end-to-end and verify ROI classification + filters."""

    pipeline = InferencePipeline(inference_config=inference_cfg)

    # First run with the real randomly-initialized detector (low threshold so boxes pass through)
    pipeline.update_settings(score_threshold=0.0)
    raw_result = pipeline.process_frame(sample_bgr_frame)
    assert raw_result.annotated_frame.shape == sample_bgr_frame.shape
    assert raw_result.latency_ms > 0.0

    # Now verify deterministic Stage 1 -> Stage 2 crop classification & overlay rendering
    def fake_detector(_images):
        return [
            {
                "boxes": torch.tensor([[12.0, 16.0, 60.0, 64.0], [68.0, 60.0, 116.0, 108.0]]),
                "labels": torch.tensor([1, 2]),
                "scores": torch.tensor([0.92, 0.87]),
            }
        ]

    monkeypatch.setattr(pipeline, "_detector", fake_detector)
    pipeline.update_settings(
        active_filters=[constants.FilterType.GRAYSCALE],
        score_threshold=0.5,
        apply_filters_to_model=False,
        show_overlays=True,
    )

    result = pipeline.process_frame(sample_bgr_frame)
    assert len(result.detections) == 2
    assert result.detections[0].det_label == "cat"
    assert result.detections[1].det_label == "dog"
    assert result.detections[0].cls_label in {"cats", "dogs"}
    assert 0.0 <= result.detections[0].cls_score <= 1.0
    assert result.annotated_frame.shape == sample_bgr_frame.shape

    # Disable overlays + enable grayscale -> output pixels should be pure grayscale
    pipeline.update_settings(show_overlays=False)
    gray_result = pipeline.process_frame(sample_bgr_frame)
    assert np.array_equal(gray_result.annotated_frame[:, :, 0], gray_result.annotated_frame[:, :, 1])
