import functools
from typing import Any, Iterator

import torch
import torchvision
from torch import nn
from torchvision.models import detection as tv_detection
from torchvision.models.detection import _utils as det_utils
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.fcos import FCOSHead
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

from vision_trains import constants, registry
from vision_trains.data_structures import configs as config
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def _replace_fc_head(model: nn.Module, backbone: constants.ModelBackbone, num_classes: int) -> None:
    """Replace linear ``fc`` head (and auxiliary heads for Inception / GoogLeNet)."""

    if backbone.is_inception and getattr(model, "AuxLogits", None) is not None:
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, num_classes)
    if backbone.is_googlenet:
        for aux_name in ("aux1", "aux2"):
            aux_mod = getattr(model, aux_name, None)
            if aux_mod is not None:
                aux_mod.fc2 = nn.Linear(aux_mod.fc2.in_features, num_classes)
    model.fc = nn.Linear(model.fc.in_features, num_classes)


def _replace_classifier_head(model: nn.Module, backbone: constants.ModelBackbone, num_classes: int) -> nn.Module:
    """Replace the classification output head across all 80 supported TorchVision architectures."""

    if (
        backbone.is_resnet
        or backbone.is_regnet
        or backbone.is_shufflenet
        or backbone.is_inception
        or backbone.is_googlenet
    ):
        _replace_fc_head(model, backbone, num_classes)
    elif backbone.is_squeezenet:
        model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=(1, 1), stride=(1, 1))
        model.num_classes = num_classes
    elif backbone.is_densenet:
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    elif backbone.is_vit:
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    elif backbone.is_swin:
        model.head = nn.Linear(model.head.in_features, num_classes)
    elif backbone.is_classifier and isinstance(getattr(model, "classifier", None), nn.Sequential):
        last_layer = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last_layer.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported classifier backbone: {backbone}")

    return model


def initialize_classifier(model_config: config.ModelConfig) -> nn.Module:
    """Initialize a TorchVision or custom-registered classification model.

    Args:
        model_config (config.ModelConfig): The model configuration.

    Returns:
        nn.Module: The initialized classification model.
    """

    local_logger.info("Initializing classifier with the following configuration: %s.", model_config)

    backbone_name = str(model_config.backbone)
    custom_builder = registry.get_backbone_builder(backbone_name, task=constants.TaskType.CLASSIFICATION)
    if custom_builder is not None:
        return registry.invoke_custom_backbone(
            custom_builder,
            num_classes=model_config.num_classes,
            weights=model_config.weights,
        )

    if not isinstance(model_config.backbone, constants.ModelBackbone) or not model_config.backbone.is_classifier:
        raise ValueError(f"Unsupported classifier backbone: {model_config.backbone}")

    kwargs: dict[str, Any] = {"weights": model_config.weights}
    if model_config.weights is None and (model_config.backbone.is_googlenet or model_config.backbone.is_inception):
        kwargs["init_weights"] = True

    model = getattr(torchvision.models, model_config.backbone)(**kwargs)
    return _replace_classifier_head(model, model_config.backbone, model_config.num_classes)


def _replace_detector_head(
    model: nn.Module,
    backbone: constants.ModelBackbone,
    num_classes_with_bg: int,
) -> nn.Module:
    """Replace the classification/box prediction head of a TorchVision detector."""

    if backbone.is_fasterrcnn:
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes_with_bg)
    elif backbone.is_retinanet:
        num_anchors = model.head.classification_head.num_anchors
        in_channels = model.backbone.out_channels
        norm_layer = (
            functools.partial(nn.GroupNorm, 32)
            if backbone is constants.ModelBackbone.RETINANET_RESNET50_FPN_V2
            else None
        )
        model.head.classification_head = RetinaNetClassificationHead(
            in_channels,
            num_anchors,
            num_classes_with_bg,
            norm_layer=norm_layer,
        )
    elif backbone.is_fcos:
        num_anchors = model.head.classification_head.num_anchors
        in_channels = model.backbone.out_channels
        model.head = FCOSHead(in_channels, num_anchors, num_classes_with_bg)
    elif backbone.is_ssd:
        in_channels = det_utils.retrieve_out_channels(model.backbone, (300, 300))
        num_anchors = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDClassificationHead(in_channels, num_anchors, num_classes_with_bg)
    elif backbone.is_ssdlite:
        in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
        num_anchors = model.anchor_generator.num_anchors_per_location()
        norm_layer = functools.partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
        model.head.classification_head = SSDLiteClassificationHead(
            in_channels,
            num_anchors,
            num_classes_with_bg,
            norm_layer,
        )
    else:
        raise ValueError(f"Unsupported detector backbone: {backbone}")

    return model


def initialize_detector(
    model_config: config.ModelConfig,
    image_mean: list[float] | None = None,
    image_std: list[float] | None = None,
) -> nn.Module:
    """Initialize a TorchVision or custom-registered object detection model.

    Class ``0`` is automatically reserved for the background class, so the detector head
    is configured with ``model_config.num_classes + 1`` classes.
    """

    local_logger.info("Initializing detector with the following configuration: %s.", model_config)

    backbone_name = str(model_config.backbone)
    custom_builder = registry.get_backbone_builder(backbone_name, task=constants.TaskType.DETECTION)
    if custom_builder is not None:
        return registry.invoke_custom_backbone(
            custom_builder,
            num_classes=model_config.num_classes,
            weights=model_config.weights,
            image_mean=image_mean,
            image_std=image_std,
        )

    if not isinstance(model_config.backbone, constants.ModelBackbone) or not model_config.backbone.is_detector:
        raise ValueError(f"Unsupported detector backbone: {model_config.backbone}")

    builder = getattr(tv_detection, model_config.backbone)
    if model_config.weights is None:
        model = builder(weights=None, weights_backbone=None)
    else:
        model = builder(weights=model_config.weights)

    num_classes_with_bg = model_config.num_classes + 1
    model = _replace_detector_head(model, model_config.backbone, num_classes_with_bg)

    if image_mean is not None and hasattr(model, "transform"):
        model.transform.image_mean = list(image_mean)
    if image_std is not None and hasattr(model, "transform"):
        model.transform.image_std = list(image_std)

    return model


def initialize_optimizer(
    params: Iterator[Any],
    optimizer_config: config.OptimizerConfig,
) -> torch.optim.Optimizer:
    """Get optimizer for a specific model."""

    local_logger.info("Creating optimizer with config %s", optimizer_config)

    if optimizer_config.name is constants.OptimizerType.SGD:
        return torch.optim.SGD(
            params,
            lr=optimizer_config.lr,
            momentum=optimizer_config.momentum if optimizer_config.momentum else 0.0,
            weight_decay=optimizer_config.weight_decay if optimizer_config.weight_decay else 0.0,
        )

    if optimizer_config.name is constants.OptimizerType.RMSPROP:
        return torch.optim.RMSprop(
            params,
            lr=optimizer_config.lr,
            momentum=optimizer_config.momentum if optimizer_config.momentum else 0.0,
            weight_decay=optimizer_config.weight_decay if optimizer_config.weight_decay else 0.0,
            alpha=optimizer_config.alpha if optimizer_config.alpha else 0.99,
        )

    if optimizer_config.name is constants.OptimizerType.ADAM:
        return torch.optim.Adam(
            params,
            lr=optimizer_config.lr,
            betas=optimizer_config.betas if optimizer_config.betas else (0.9, 0.999),
            weight_decay=optimizer_config.weight_decay if optimizer_config.weight_decay else 0.0,
        )

    if optimizer_config.name is constants.OptimizerType.ADAMW:
        return torch.optim.AdamW(
            params,
            lr=optimizer_config.lr,
            betas=optimizer_config.betas if optimizer_config.betas else (0.9, 0.999),
            weight_decay=optimizer_config.weight_decay if optimizer_config.weight_decay else 0.0,
        )

    raise ValueError(f"Invalid optimizer type: {optimizer_config.name}")


def initialize_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_config: config.SchedulerConfig,
    num_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Get scheduler for a specific optimizer."""

    local_logger.info("Creating scheduler with config %s", scheduler_config)

    if scheduler_config.name is constants.SchedulerType.STEP:
        return torch.optim.lr_scheduler.StepLR(
            optimizer=optimizer,
            step_size=scheduler_config.step_size,  # type: ignore[arg-type]
            gamma=scheduler_config.gamma,  # type: ignore[arg-type]
        )

    if scheduler_config.name is constants.SchedulerType.COSINE:
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer=optimizer,
            T_max=num_epochs,
            eta_min=scheduler_config.lr_min,  # type: ignore[arg-type]
        )

    raise ValueError(f"Invalid scheduler type: {scheduler_config.name}")
