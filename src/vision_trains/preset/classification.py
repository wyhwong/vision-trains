from typing import Any

from vision_trains.constants import IMAGENET_MEAN, IMAGENET_STD


def classification_fast_cpu(
    trainset_dir: str = "./dataset/train",
    valset_dir: str = "./dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """Lightweight SqueezeNet classification preset suited for quick CPU prototyping."""

    cfg: dict[str, Any] = {
        "task": "classification",
        "enable_training": True,
        "enable_evaluation": evalset_dir is not None,
        "dataloader": {"batch_size": 8, "num_workers": 0},
        "preprocessing": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "resize_config": {
                "width": 128,
                "height": 128,
                "interpolation": "bicubic",
                "padding": None,
                "maintain_aspect_ratio": False,
            },
            "spatial_config": {
                "hflip_prob": 0.5,
                "vflip_prob": 0.0,
                "max_rotate_in_degree": 10.0,
                "allow_center_crop": False,
                "allow_random_crop": False,
            },
        },
        "model": {
            "backbone": "squeezenet1_0",
            "num_classes": num_classes,
            "weights": "DEFAULT",
            "checkpoint_path": None,
        },
        "training": {
            "name": "classification-fast-cpu",
            "num_epochs": 5,
            "device": "cpu",
            "precision": 32,
            "criterion": "loss",
            "trainset_dir": trainset_dir,
            "valset_dir": valset_dir,
            "validate_every": 1,
            "save_every": 1,
            "patience": 5,
            "random_seed": 42,
            "optimizer": {"name": "adam", "lr": 1e-4, "weight_decay": 1e-4, "betas": [0.9, 0.999]},
            "scheduler": {"name": "step", "step_size": 3, "gamma": 0.5},
        },
    }
    if evalset_dir is not None:
        cfg["evaluation"] = {
            "name": "classification-fast-cpu",
            "evalset_dir": evalset_dir,
            "device": "cpu",
            "precision": 32,
            "random_seed": 42,
            "models": [dict(cfg["model"])],
        }
    return cfg


def classification_resnet18(
    trainset_dir: str = "./dataset/train",
    valset_dir: str = "./dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """Balanced ResNet-18 classification preset for standard fine-tuning."""

    cfg: dict[str, Any] = {
        "task": "classification",
        "enable_training": True,
        "enable_evaluation": evalset_dir is not None,
        "dataloader": {"batch_size": 16, "num_workers": 4},
        "preprocessing": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
            "resize_config": {
                "width": 224,
                "height": 224,
                "interpolation": "bilinear",
                "padding": None,
                "maintain_aspect_ratio": False,
            },
            "spatial_config": {
                "hflip_prob": 0.5,
                "vflip_prob": 0.0,
                "max_rotate_in_degree": 15.0,
                "allow_center_crop": False,
                "allow_random_crop": False,
            },
            "color_config": {"allow_gray_scale": False, "allow_random_color": True},
        },
        "model": {
            "backbone": "resnet18",
            "num_classes": num_classes,
            "weights": "DEFAULT",
            "checkpoint_path": None,
        },
        "training": {
            "name": "classification-resnet18",
            "num_epochs": 20,
            "device": "auto",
            "precision": 32,
            "criterion": "loss",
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
            "name": "classification-resnet18",
            "evalset_dir": evalset_dir,
            "device": "auto",
            "precision": 32,
            "random_seed": 42,
            "models": [dict(cfg["model"])],
        }
    return cfg


def classification_resnet50_high_acc(
    trainset_dir: str = "./dataset/train",
    valset_dir: str = "./dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 2,
) -> dict[str, Any]:
    """Higher-capacity ResNet-50 classification preset with aspect-ratio padding and ONNX export."""

    cfg = classification_resnet18(
        trainset_dir=trainset_dir,
        valset_dir=valset_dir,
        evalset_dir=evalset_dir,
        num_classes=num_classes,
    )
    cfg["model"]["backbone"] = "resnet50"
    cfg["preprocessing"]["resize_config"]["maintain_aspect_ratio"] = True
    cfg["preprocessing"]["resize_config"]["padding"] = "center"
    cfg["training"]["name"] = "classification-resnet50"
    cfg["training"]["num_epochs"] = 30
    cfg["training"]["criterion"] = "accuracy"
    cfg["training"]["export_best_as_onnx"] = True
    if "evaluation" in cfg:
        cfg["evaluation"]["name"] = "classification-resnet50"
        cfg["evaluation"]["models"] = [dict(cfg["model"])]
    return cfg


def classification_imbalanced(
    trainset_dir: str = "./dataset/train",
    valset_dir: str = "./dataset/val",
    evalset_dir: str | None = None,
    num_classes: int = 3,
) -> dict[str, Any]:
    """Imbalanced classification preset using Focal loss, weighted sampling, MixUp, and macro F1."""

    cfg = classification_resnet18(
        trainset_dir=trainset_dir,
        valset_dir=valset_dir,
        evalset_dir=evalset_dir,
        num_classes=num_classes,
    )
    cfg["dataloader"]["use_weighted_sampler"] = True
    cfg["training"]["name"] = "classification-imbalanced"
    cfg["training"]["criterion"] = "f1"
    cfg["training"]["loss_type"] = "focal"
    cfg["training"]["focal_gamma"] = 2.0
    cfg["training"]["class_weights"] = "auto"
    cfg["training"]["mixup_alpha"] = 0.2
    if "evaluation" in cfg:
        cfg["evaluation"]["name"] = "classification-imbalanced"
        cfg["evaluation"]["enable_explainability"] = True
        cfg["evaluation"]["enable_error_analysis"] = True
    return cfg


CLASSIFICATION_PRESETS = {
    "classification_fast_cpu": classification_fast_cpu,
    "classification_resnet18": classification_resnet18,
    "classification_resnet50_high_acc": classification_resnet50_high_acc,
    "classification_imbalanced": classification_imbalanced,
}
