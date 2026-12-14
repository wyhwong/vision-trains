from vision_trains.constants import ModelBackbone
from vision_trains.core.model.utils import initialize_detector
from vision_trains.data_structures.configs import ModelConfig


def detector_config_factory(backbone: ModelBackbone, num_classes: int = 2) -> ModelConfig:
    """Return a detector model configuration without downloading pretrained weights."""

    return ModelConfig(backbone=backbone, num_classes=num_classes, weights=None)


def test_initialize_fasterrcnn() -> None:
    """Test initializing a lightweight Faster R-CNN backbone without downloading weights."""

    model = initialize_detector(detector_config_factory(ModelBackbone.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN, 2))
    assert model.roi_heads.box_predictor.cls_score.out_features == 3


def test_initialize_ssdlite() -> None:
    """Test initializing a lightweight SSDLite backbone without downloading weights."""

    model = initialize_detector(detector_config_factory(ModelBackbone.SSDLITE320_MOBILENET_V3_LARGE, 2))
    assert model.head.classification_head.num_columns == 3


def test_initialize_retinanet_and_fcos() -> None:
    """Test initializing representative RetinaNet and FCOS backbones without downloading weights."""

    retinanet = initialize_detector(detector_config_factory(ModelBackbone.RETINANET_RESNET50_FPN, 3))
    assert retinanet.head.classification_head.num_classes == 4

    fcos = initialize_detector(detector_config_factory(ModelBackbone.FCOS_RESNET50_FPN, 2))
    assert fcos.head.classification_head.num_classes == 3


def test_initialize_detector_sets_normalization_stats() -> None:
    """Test that custom image mean and std are applied to the detector transform."""

    mean = [0.5, 0.5, 0.5]
    std = [0.25, 0.25, 0.25]
    model = initialize_detector(
        detector_config_factory(ModelBackbone.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN),
        image_mean=mean,
        image_std=std,
    )
    assert model.transform.image_mean == mean
    assert model.transform.image_std == std
