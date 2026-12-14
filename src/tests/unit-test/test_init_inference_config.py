import pytest
from pydantic import ValidationError

from vision_trains import constants
from vision_trains.data_structures import configs as config


@pytest.fixture(name="det_model")
def det_model_fixture() -> config.ModelConfig:
    """Return a valid detection ModelConfig."""

    return config.ModelConfig(
        backbone=constants.ModelBackbone.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN,
        num_classes=2,
        weights=None,
    )


@pytest.fixture(name="cls_model")
def cls_model_fixture() -> config.ModelConfig:
    """Return a valid classification ModelConfig."""

    return config.ModelConfig(
        backbone=constants.ModelBackbone.SQUEEZENET1_0,
        num_classes=2,
        weights=None,
    )


@pytest.fixture(name="preproc")
def preproc_fixture() -> config.PreprocessingConfig:
    """Return a valid PreprocessingConfig."""

    return config.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5],
        std=[0.25, 0.25, 0.25],
        resize_config=config.ResizeConfig(width=64, height=64),
    )


def test_init_inference_config_camera_and_url(
    det_model: config.ModelConfig,
    cls_model: config.ModelConfig,
    preproc: config.PreprocessingConfig,
) -> None:
    """Test InferenceConfig with camera index, numeric string, and online URL."""

    cfg_cam = config.InferenceConfig(
        detector=det_model,
        classifier=cls_model,
        detector_preprocessing=preproc,
        classifier_preprocessing=preproc,
        source="0",
        active_filters=[constants.FilterType.GRAYSCALE],
    )
    assert cfg_cam.source == 0
    assert cfg_cam.active_filters == [constants.FilterType.GRAYSCALE]

    cfg_url = config.InferenceConfig(
        detector=det_model,
        classifier=cls_model,
        detector_preprocessing=preproc,
        classifier_preprocessing=preproc,
        source="rtsp://example.com/live/stream",
    )
    assert cfg_url.source == "rtsp://example.com/live/stream"


def test_init_inference_config_single_stage_and_validation(
    det_model: config.ModelConfig,
    cls_model: config.ModelConfig,
    preproc: config.PreprocessingConfig,
) -> None:
    """Supports two-stage, detector-only, and classifier-only modes while rejecting missing models/preprocessing."""

    # Rejects when neither model is configured
    with pytest.raises(ValidationError):
        config.InferenceConfig(
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
        )

    # Rejects detector without detector_preprocessing
    with pytest.raises(ValidationError):
        config.InferenceConfig(detector=det_model)

    # Rejects classifier without classifier_preprocessing
    with pytest.raises(ValidationError):
        config.InferenceConfig(classifier=cls_model)

    # Detector-only single-stage succeeds
    det_only = config.InferenceConfig(detector=det_model, detector_preprocessing=preproc)
    assert det_only.deployment_mode == "detector_only"

    # Classifier-only single-stage succeeds
    cls_only = config.InferenceConfig(classifier=cls_model, classifier_preprocessing=preproc)
    assert cls_only.deployment_mode == "classifier_only"

    # Multi-source validation
    multi = config.InferenceConfig(
        classifier=cls_model,
        classifier_preprocessing=preproc,
        sources=["0", "rtsp://example.com/cam2"],
    )
    assert multi.resolved_sources == [0, "rtsp://example.com/cam2"]

    with pytest.raises(ValidationError):
        config.InferenceConfig(
            classifier=cls_model,
            classifier_preprocessing=preproc,
            sources=[],
        )


def test_init_inference_config_rejects_mismatched_backbones(
    det_model: config.ModelConfig,
    cls_model: config.ModelConfig,
    preproc: config.PreprocessingConfig,
) -> None:
    """Reject classifier backbone in detector field and vice versa."""

    with pytest.raises(ValueError):
        config.InferenceConfig(
            detector=cls_model,
            classifier=cls_model,
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
        )

    with pytest.raises(ValueError):
        config.InferenceConfig(
            detector=det_model,
            classifier=det_model,
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
        )


def test_init_inference_config_rejects_invalid_params(
    det_model: config.ModelConfig,
    cls_model: config.ModelConfig,
    preproc: config.PreprocessingConfig,
) -> None:
    """Reject negative camera index, empty source, out-of-range threshold/port/quality."""

    with pytest.raises(ValueError):
        config.InferenceConfig(
            detector=det_model,
            classifier=cls_model,
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
            source=-1,
        )

    with pytest.raises(ValueError):
        config.InferenceConfig(
            detector=det_model,
            classifier=cls_model,
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
            source="   ",
        )

    with pytest.raises(ValueError):
        config.InferenceConfig(
            detector=det_model,
            classifier=cls_model,
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
            score_threshold=1.5,
        )

    with pytest.raises(ValueError):
        config.InferenceConfig(
            detector=det_model,
            classifier=cls_model,
            detector_preprocessing=preproc,
            classifier_preprocessing=preproc,
            port=70000,
        )
