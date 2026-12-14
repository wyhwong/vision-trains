from typing import Any

from vision_trains.constants import (
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    DEFAULT_TRACKER_IOU_THRESHOLD,
    DEFAULT_TRACKER_MAX_MISSED_FRAMES,
    DEFAULT_WINDOW_NAME,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


def deploy_realtime_fast(
    source: int | str = 0,
    det_num_classes: int = 2,
    cls_num_classes: int = 2,
    device: str = "auto",
) -> dict[str, Any]:
    """Fast real-time deployment preset (Faster R-CNN MobileNetV3-320 + SqueezeNet)."""

    return {
        "source": source,
        "device": device,
        "score_threshold": DEFAULT_SCORE_THRESHOLD,
        "host": DEFAULT_SERVER_HOST,
        "port": DEFAULT_SERVER_PORT,
        "window_name": DEFAULT_WINDOW_NAME,
        "active_filters": [],
        "apply_filters_to_model": False,
        "show_overlays": True,
        "show_hud": True,
        "headless": False,
        "enable_query_endpoints": False,
        "tracker_iou_threshold": DEFAULT_TRACKER_IOU_THRESHOLD,
        "tracker_max_missed_frames": DEFAULT_TRACKER_MAX_MISSED_FRAMES,
        "detector": {
            "backbone": "fasterrcnn_mobilenet_v3_large_320_fpn",
            "num_classes": det_num_classes,
            "weights": "DEFAULT",
            "checkpoint_path": None,
        },
        "classifier": {
            "backbone": "squeezenet1_0",
            "num_classes": cls_num_classes,
            "weights": "DEFAULT",
            "checkpoint_path": None,
        },
        "detector_preprocessing": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "resize_config": {"width": 320, "height": 320},
        },
        "classifier_preprocessing": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "resize_config": {"width": 224, "height": 224},
        },
        "detector_labels": None,
        "classifier_labels": None,
    }


def deploy_realtime_accurate(
    source: int | str = 0,
    det_num_classes: int = 2,
    cls_num_classes: int = 2,
    device: str = "auto",
) -> dict[str, Any]:
    """Higher-accuracy real-time deployment preset (Faster R-CNN ResNet50 FPN v2 + ResNet18)."""

    cfg = deploy_realtime_fast(
        source=source,
        det_num_classes=det_num_classes,
        cls_num_classes=cls_num_classes,
        device=device,
    )
    cfg["detector"]["backbone"] = "fasterrcnn_resnet50_fpn_v2"
    cfg["classifier"]["backbone"] = "resnet18"
    cfg["detector_preprocessing"]["resize_config"] = {"width": 512, "height": 512}
    cfg["enable_query_endpoints"] = True
    return cfg


def deploy_edge_ssdlite(
    source: int | str = 0,
    det_num_classes: int = 2,
    cls_num_classes: int = 2,
    device: str = "auto",
) -> dict[str, Any]:
    """Lightweight edge deployment preset (SSDLite320 MobileNetV3 + ResNet18)."""

    cfg = deploy_realtime_fast(
        source=source,
        det_num_classes=det_num_classes,
        cls_num_classes=cls_num_classes,
        device=device,
    )
    cfg["detector"]["backbone"] = "ssdlite320_mobilenet_v3_large"
    cfg["classifier"]["backbone"] = "resnet18"
    return cfg


def deploy_detector_only(
    source: int | str = 0,
    det_num_classes: int = 2,
    cls_num_classes: int = 2,  # pylint: disable=unused-argument
    device: str = "auto",
) -> dict[str, Any]:
    """Single-stage object detector deployment preset (no secondary ROI classifier)."""

    cfg = deploy_edge_ssdlite(
        source=source,
        det_num_classes=det_num_classes,
        device=device,
    )
    cfg["classifier"] = None
    cfg["classifier_preprocessing"] = None
    return cfg


def deploy_classifier_only(
    source: int | str = 0,
    det_num_classes: int = 2,  # pylint: disable=unused-argument
    cls_num_classes: int = 2,
    device: str = "auto",
) -> dict[str, Any]:
    """Single-stage full-frame classifier deployment preset (no detector)."""

    cfg = deploy_realtime_fast(
        source=source,
        cls_num_classes=cls_num_classes,
        device=device,
    )
    cfg["detector"] = None
    cfg["detector_preprocessing"] = None
    return cfg


DEPLOYMENT_PRESETS = {
    "deploy_realtime_fast": deploy_realtime_fast,
    "deploy_realtime_accurate": deploy_realtime_accurate,
    "deploy_edge_ssdlite": deploy_edge_ssdlite,
    "deploy_detector_only": deploy_detector_only,
    "deploy_classifier_only": deploy_classifier_only,
}
