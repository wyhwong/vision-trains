"""Plugin registry for custom PyTorch model backbones and real-time OpenCV frame filters."""

from collections.abc import Callable
from typing import Any

import numpy as np
from torch import nn

from vision_trains import constants as C
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)

BackboneBuilder = Callable[..., nn.Module]
FilterCallable = Callable[[np.ndarray], np.ndarray]

_CLASSIFIER_REGISTRY: dict[str, BackboneBuilder] = {}
_DETECTOR_REGISTRY: dict[str, BackboneBuilder] = {}
_FILTER_REGISTRY: dict[str, FilterCallable] = {}


def _normalize_task(task: C.TaskType | str) -> C.TaskType:
    """Normalize a task string or TaskType into a TaskType enum."""

    return task if isinstance(task, C.TaskType) else C.TaskType(task)


def _validate_registry_name(name: str, kind: str) -> str:
    """Ensure a registry name is a non-empty stripped string."""

    cleaned = name.strip()
    if not cleaned:
        raise ValueError(f"Custom {kind} name must be a non-empty string.")
    return cleaned


def register_backbone(
    name: str,
    task: C.TaskType | str = C.TaskType.CLASSIFICATION,
    builder: BackboneBuilder | None = None,
    *,
    overwrite: bool = False,
) -> Callable[[BackboneBuilder], BackboneBuilder] | BackboneBuilder:
    """Register a custom PyTorch classifier or detector backbone builder.

    Can be used either as a decorator::

        @register_backbone("my_tiny_cnn", task="classification")
        def build_tiny_cnn(num_classes: int, weights: str | None = None) -> nn.Module:
            ...

    or directly as ``register_backbone("my_tiny_cnn", task="classification", builder=fn)``.

    For detectors, ``num_classes`` passed to the builder is the foreground class count
    (consistent with ``ModelConfig.num_classes``); detectors should output ``num_classes + 1``
    classes with background as class ``0``.
    """

    cleaned = _validate_registry_name(name, "backbone")
    task_enum = _normalize_task(task)
    target_map = _DETECTOR_REGISTRY if task_enum is C.TaskType.DETECTION else _CLASSIFIER_REGISTRY
    other_map = _CLASSIFIER_REGISTRY if task_enum is C.TaskType.DETECTION else _DETECTOR_REGISTRY

    def _register(fn: BackboneBuilder) -> BackboneBuilder:
        if not callable(fn):
            raise TypeError(f"Backbone builder for '{cleaned}' must be callable.")
        if not overwrite and (cleaned in target_map or cleaned in other_map):
            raise ValueError(f"Custom backbone '{cleaned}' is already registered. Pass overwrite=True to replace it.")
        other_map.pop(cleaned, None)
        target_map[cleaned] = fn
        local_logger.info("Registered custom %s backbone '%s'.", task_enum.value, cleaned)
        return fn

    if builder is not None:
        return _register(builder)
    return _register


def register_classifier(
    name: str,
    builder: BackboneBuilder | None = None,
    *,
    overwrite: bool = False,
) -> Callable[[BackboneBuilder], BackboneBuilder] | BackboneBuilder:
    """Convenience decorator to register a custom classification backbone."""

    return register_backbone(name=name, task=C.TaskType.CLASSIFICATION, builder=builder, overwrite=overwrite)


def register_detector(
    name: str,
    builder: BackboneBuilder | None = None,
    *,
    overwrite: bool = False,
) -> Callable[[BackboneBuilder], BackboneBuilder] | BackboneBuilder:
    """Convenience decorator to register a custom object detection backbone."""

    return register_backbone(name=name, task=C.TaskType.DETECTION, builder=builder, overwrite=overwrite)


def unregister_backbone(name: str) -> bool:
    """Remove a custom backbone from the registry. Returns True if removed."""

    removed_cls = _CLASSIFIER_REGISTRY.pop(name, None) is not None
    removed_det = _DETECTOR_REGISTRY.pop(name, None) is not None
    return removed_cls or removed_det


def get_backbone_builder(name: str, task: C.TaskType | str | None = None) -> BackboneBuilder | None:
    """Look up a registered custom backbone builder by name and optional task."""

    if task is not None:
        task_enum = _normalize_task(task)
        if task_enum is C.TaskType.DETECTION:
            return _DETECTOR_REGISTRY.get(name)
        return _CLASSIFIER_REGISTRY.get(name)
    return _CLASSIFIER_REGISTRY.get(name) or _DETECTOR_REGISTRY.get(name)


def list_custom_backbones(task: C.TaskType | str | None = None) -> list[str]:
    """Return sorted names of registered custom backbones, optionally filtered by task."""

    if task is None:
        return sorted(set(_CLASSIFIER_REGISTRY) | set(_DETECTOR_REGISTRY))
    task_enum = _normalize_task(task)
    if task_enum is C.TaskType.DETECTION:
        return sorted(_DETECTOR_REGISTRY)
    return sorted(_CLASSIFIER_REGISTRY)


def is_classifier_backbone(backbone: C.ModelBackbone | str) -> bool:
    """Return True if ``backbone`` is a built-in or custom-registered classification backbone."""

    if isinstance(backbone, C.ModelBackbone):
        return backbone.is_classifier
    try:
        return C.ModelBackbone(backbone).is_classifier
    except ValueError:
        return backbone in _CLASSIFIER_REGISTRY


def is_detector_backbone(backbone: C.ModelBackbone | str) -> bool:
    """Return True if ``backbone`` is a built-in or custom-registered detection backbone."""

    if isinstance(backbone, C.ModelBackbone):
        return backbone.is_detector
    try:
        return C.ModelBackbone(backbone).is_detector
    except ValueError:
        return backbone in _DETECTOR_REGISTRY


def is_registered_backbone(name: str) -> bool:
    """Return True if ``name`` is registered as either a custom classifier or detector."""

    return name in _CLASSIFIER_REGISTRY or name in _DETECTOR_REGISTRY


def register_filter(
    name: str,
    fn: FilterCallable | None = None,
    *,
    overwrite: bool = False,
) -> Callable[[FilterCallable], FilterCallable] | FilterCallable:
    """Register a custom real-time BGR frame filter ``(np.ndarray) -> np.ndarray``.

    Can be used as a decorator::

        @register_filter("warm_tint")
        def warm_tint(frame_bgr: np.ndarray) -> np.ndarray:
            ...
    """

    cleaned = _validate_registry_name(name, "filter")

    def _register(filter_fn: FilterCallable) -> FilterCallable:
        if not callable(filter_fn):
            raise TypeError(f"Filter function for '{cleaned}' must be callable.")
        builtin_names = {f.value for f in C.FilterType}
        if not overwrite and (cleaned in _FILTER_REGISTRY or cleaned in builtin_names):
            raise ValueError(f"Filter '{cleaned}' is already registered. Pass overwrite=True to replace it.")
        _FILTER_REGISTRY[cleaned] = filter_fn
        local_logger.info("Registered custom frame filter '%s'.", cleaned)
        return filter_fn

    if fn is not None:
        return _register(fn)
    return _register


def unregister_filter(name: str) -> bool:
    """Remove a custom frame filter from the registry. Returns True if removed."""

    return _FILTER_REGISTRY.pop(name, None) is not None


def get_custom_filter(name: str) -> FilterCallable | None:
    """Return a registered custom frame filter callable by name, or ``None``."""

    return _FILTER_REGISTRY.get(name)


def list_custom_filters() -> list[str]:
    """Return sorted names of registered custom frame filters."""

    return sorted(_FILTER_REGISTRY)


def is_registered_filter(name: C.FilterType | str) -> bool:
    """Return True if ``name`` is either a built-in ``FilterType`` or a registered custom filter."""

    if isinstance(name, C.FilterType):
        return True
    if name in _FILTER_REGISTRY:
        return True
    try:
        C.FilterType(name)
        return True
    except ValueError:
        return False


def clear_registries() -> None:
    """Clear all custom backbones and filters (primarily useful for test isolation)."""

    _CLASSIFIER_REGISTRY.clear()
    _DETECTOR_REGISTRY.clear()
    _FILTER_REGISTRY.clear()


def invoke_custom_backbone(
    builder: BackboneBuilder,
    num_classes: int,
    weights: str | None = None,
    **extra_kwargs: Any,
) -> nn.Module:
    """Invoke a custom backbone builder, passing only parameters it accepts."""

    import inspect  # pylint: disable=import-outside-toplevel

    sig = inspect.signature(builder)
    params = sig.parameters
    accepts_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidate_kwargs: dict[str, Any] = {"num_classes": num_classes, "weights": weights, **extra_kwargs}
    if accepts_var_kw:
        call_kwargs = candidate_kwargs
    else:
        call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}

    model = builder(**call_kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError(f"Custom backbone builder must return an nn.Module, got {type(model).__name__}.")
    return model


__all__ = [
    "BackboneBuilder",
    "FilterCallable",
    "clear_registries",
    "get_backbone_builder",
    "get_custom_filter",
    "invoke_custom_backbone",
    "is_classifier_backbone",
    "is_detector_backbone",
    "is_registered_backbone",
    "is_registered_filter",
    "list_custom_backbones",
    "list_custom_filters",
    "register_backbone",
    "register_classifier",
    "register_detector",
    "register_filter",
    "unregister_backbone",
    "unregister_filter",
]
