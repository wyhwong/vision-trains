from typing import Any, Callable

from vision_trains.data_structures import InferenceConfig, PipelineConfig
from vision_trains.preset.classification import (
    CLASSIFICATION_PRESETS,
    classification_fast_cpu,
    classification_imbalanced,
    classification_resnet18,
    classification_resnet50_high_acc,
)
from vision_trains.preset.deployment import (
    DEPLOYMENT_PRESETS,
    deploy_classifier_only,
    deploy_detector_only,
    deploy_edge_ssdlite,
    deploy_realtime_accurate,
    deploy_realtime_fast,
)
from vision_trains.preset.detection import (
    DETECTION_PRESETS,
    detection_fast_mobilenet,
    detection_fasterrcnn_resnet50,
    detection_retinanet_resnet50,
    detection_ssdlite_edge,
)
from vision_trains.utils.file import save_as_yml

PresetFactory = Callable[..., dict[str, Any]]

PRESET_CATEGORIES: dict[str, dict[str, PresetFactory]] = {
    "classification": CLASSIFICATION_PRESETS,
    "detection": DETECTION_PRESETS,
    "deployment": DEPLOYMENT_PRESETS,
}

ALL_PRESETS: dict[str, PresetFactory] = {
    **CLASSIFICATION_PRESETS,
    **DETECTION_PRESETS,
    **DEPLOYMENT_PRESETS,
}


def list_presets(category: str | None = None) -> list[str]:
    """List available preset configuration names, optionally filtered by category.

    Args:
        category (str | None): Optional category (``classification``, ``detection``, or ``deployment``).

    Returns:
        list[str]: Sorted list of preset names.
    """

    if category is None:
        return sorted(ALL_PRESETS.keys())

    if category not in PRESET_CATEGORIES:
        valid = ", ".join(sorted(PRESET_CATEGORIES.keys()))
        raise ValueError(f"Unknown preset category '{category}'. Choose from: {valid}")

    return sorted(PRESET_CATEGORIES[category].keys())


def get_preset(name: str, **kwargs: Any) -> dict[str, Any]:
    """Build a preset configuration dictionary by name.

    Args:
        name (str): Preset name (see ``list_presets()``).
        **kwargs: Keyword arguments forwarded to the preset factory.

    Returns:
        dict[str, Any]: Ready-to-use configuration dictionary.
    """

    if name not in ALL_PRESETS:
        valid = ", ".join(list_presets())
        raise ValueError(f"Unknown preset '{name}'. Available presets: {valid}")

    return ALL_PRESETS[name](**kwargs)


def get_pipeline_preset(
    name: str,
    trainset_dir: str,
    valset_dir: str,
    num_classes: int = 2,
    evalset_dir: str | None = None,
) -> PipelineConfig:
    """Return a validated ``PipelineConfig`` from a classification or detection preset."""

    if name not in CLASSIFICATION_PRESETS and name not in DETECTION_PRESETS:
        valid = ", ".join(sorted(list(CLASSIFICATION_PRESETS) + list(DETECTION_PRESETS)))
        raise ValueError(f"Preset '{name}' is not a pipeline preset. Available pipeline presets: {valid}")

    content = get_preset(
        name,
        trainset_dir=trainset_dir,
        valset_dir=valset_dir,
        evalset_dir=evalset_dir,
        num_classes=num_classes,
    )
    return PipelineConfig(**content)


def get_deployment_preset(
    name: str = "deploy_realtime_fast",
    source: int | str = 0,
    det_num_classes: int = 2,
    cls_num_classes: int = 2,
    device: str = "auto",
) -> InferenceConfig:
    """Return a validated ``InferenceConfig`` from a deployment preset."""

    if name not in DEPLOYMENT_PRESETS:
        valid = ", ".join(sorted(DEPLOYMENT_PRESETS.keys()))
        raise ValueError(f"Preset '{name}' is not a deployment preset. Available deployment presets: {valid}")

    content = get_preset(
        name,
        source=source,
        det_num_classes=det_num_classes,
        cls_num_classes=cls_num_classes,
        device=device,
    )
    return InferenceConfig(**content)


def export_preset_yml(name: str, output_path: str, **kwargs: Any) -> str:
    """Export a preset configuration as a YAML file for quick start."""

    content = get_preset(name, **kwargs)
    save_as_yml(filepath=output_path, content=content)
    return output_path


__all__ = [
    "ALL_PRESETS",
    "CLASSIFICATION_PRESETS",
    "DEPLOYMENT_PRESETS",
    "DETECTION_PRESETS",
    "PRESET_CATEGORIES",
    "classification_fast_cpu",
    "classification_imbalanced",
    "classification_resnet18",
    "classification_resnet50_high_acc",
    "deploy_classifier_only",
    "deploy_detector_only",
    "deploy_edge_ssdlite",
    "deploy_realtime_accurate",
    "deploy_realtime_fast",
    "detection_fast_mobilenet",
    "detection_fasterrcnn_resnet50",
    "detection_retinanet_resnet50",
    "detection_ssdlite_edge",
    "export_preset_yml",
    "get_deployment_preset",
    "get_pipeline_preset",
    "get_preset",
    "list_presets",
]
