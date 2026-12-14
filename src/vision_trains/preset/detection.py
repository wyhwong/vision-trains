from typing import Any

from vision_trains.constants import IMAGENET_MEAN, IMAGENET_STD


def detection_fast_mobilenet(
    trainset_dir: str = "./detection_dataset/train",
    valset_dir: str = "./detection_dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """Fast Faster R-CNN MobileNetV3-320 preset for rapid detection prototyping."""

    cfg: dict[str, Any] = {
        "task": "detection",
        "enable_training": True,
        "enable_evaluation": evalset_dir is not None,
        "dataloader": {"batch_size": 4, "num_workers": 2},
        "preprocessing": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "resize_config": {
                "width": 320,
                "height": 320,
                "interpolation": "bilinear",
                "padding": "center",
                "maintain_aspect_ratio": True,
            },
            "spatial_config": {
                "hflip_prob": 0.5,
                "vflip_prob": 0.0,
                "max_rotate_in_degree": 0.0,
                "allow_center_crop": False,
                "allow_random_crop": False,
            },
        },
        "model": {
            "backbone": "fasterrcnn_mobilenet_v3_large_320_fpn",
            "num_classes": num_classes,
            "weights": "DEFAULT",
            "checkpoint_path": None,
        },
        "training": {
            "name": "detection-fast-mobilenet",
            "num_epochs": 15,
            "device": "auto",
            "precision": 32,
            "criterion": "map",
            "score_threshold": 0.5,
            "iou_threshold": 0.5,
            "trainset_dir": trainset_dir,
            "valset_dir": valset_dir,
            "validate_every": 1,
            "save_every": 5,
            "patience": 5,
            "random_seed": 42,
            "optimizer": {"name": "adamw", "lr": 1e-4, "weight_decay": 1e-4, "betas": [0.9, 0.999]},
            "scheduler": {"name": "cosine", "lr_min": 1e-6},
        },
    }
    if evalset_dir is not None:
        cfg["evaluation"] = {
            "name": "detection-fast-mobilenet",
            "evalset_dir": evalset_dir,
            "device": "auto",
            "precision": 32,
            "random_seed": 42,
            "score_threshold": 0.5,
            "iou_threshold": 0.5,
            "models": [dict(cfg["model"])],
        }
    return cfg


def detection_fasterrcnn_resnet50(
    trainset_dir: str = "./detection_dataset/train",
    valset_dir: str = "./detection_dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """High-accuracy Faster R-CNN ResNet-50 FPN v2 detection preset."""

    cfg = detection_fast_mobilenet(
        trainset_dir=trainset_dir,
        valset_dir=valset_dir,
        evalset_dir=evalset_dir,
        num_classes=num_classes,
    )
    cfg["model"]["backbone"] = "fasterrcnn_resnet50_fpn_v2"
    cfg["preprocessing"]["resize_config"]["width"] = 640
    cfg["preprocessing"]["resize_config"]["height"] = 640
    cfg["training"]["name"] = "detection-fasterrcnn-resnet50"
    cfg["training"]["num_epochs"] = 25
    if "evaluation" in cfg:
        cfg["evaluation"]["name"] = "detection-fasterrcnn-resnet50"
        cfg["evaluation"]["models"] = [dict(cfg["model"])]
    return cfg


def detection_ssdlite_edge(
    trainset_dir: str = "./detection_dataset/train",
    valset_dir: str = "./detection_dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """Lightweight single-shot SSDLite320 MobileNetV3 detection preset for edge hardware."""

    cfg = detection_fast_mobilenet(
        trainset_dir=trainset_dir,
        valset_dir=valset_dir,
        evalset_dir=evalset_dir,
        num_classes=num_classes,
    )
    cfg["model"]["backbone"] = "ssdlite320_mobilenet_v3_large"
    cfg["training"]["name"] = "detection-ssdlite-edge"
    cfg["training"]["scheduler"] = {"name": "step", "step_size": 10, "gamma": 0.1}
    if "evaluation" in cfg:
        cfg["evaluation"]["name"] = "detection-ssdlite-edge"
        cfg["evaluation"]["models"] = [dict(cfg["model"])]
    return cfg


def detection_retinanet_resnet50(
    trainset_dir: str = "./detection_dataset/train",
    valset_dir: str = "./detection_dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """Single-stage focal-loss RetinaNet ResNet-50 FPN v2 detection preset."""

    cfg = detection_fast_mobilenet(
        trainset_dir=trainset_dir,
        valset_dir=valset_dir,
        evalset_dir=evalset_dir,
        num_classes=num_classes,
    )
    cfg["model"]["backbone"] = "retinanet_resnet50_fpn_v2"
    cfg["preprocessing"]["resize_config"]["width"] = 512
    cfg["preprocessing"]["resize_config"]["height"] = 512
    cfg["training"]["name"] = "detection-retinanet-resnet50"
    if "evaluation" in cfg:
        cfg["evaluation"]["name"] = "detection-retinanet-resnet50"
        cfg["evaluation"]["models"] = [dict(cfg["model"])]
    return cfg


DETECTION_PRESETS = {
    "detection_fast_mobilenet": detection_fast_mobilenet,
    "detection_fasterrcnn_resnet50": detection_fasterrcnn_resnet50,
    "detection_ssdlite_edge": detection_ssdlite_edge,
    "detection_retinanet_resnet50": detection_retinanet_resnet50,
}
