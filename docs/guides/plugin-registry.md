# Plugin Registry (`@register_backbone` & `@register_filter`)

`vision-trains` ships with a lightweight plugin registry (`vision_trains.registry`) so you can register **custom PyTorch models** and **custom real-time OpenCV frame filters** without modifying package source code. Once registered, custom names are accepted anywhere built-in names are accepted — Pydantic configs, YAML files, training, evaluation, export, OpenCV viewer, browser streaming, and FastAPI endpoints.

```mermaid
flowchart LR
    subgraph UserCode["Your Python Code"]
        RM["@vision_trains.register_backbone\n@register_classifier / @register_detector"]
        RF["@vision_trains.register_filter"]
    end

    subgraph Registry["vision_trains.registry"]
        BREG["Backbone Registry\n(classifiers & detectors)"]
        FREG["Filter Registry\n(BGR frame callables)"]
    end

    subgraph Pipeline["Consumed Automatically By"]
        CFG["ModelConfig & PipelineConfig\n(Pydantic validation)"]
        TRAIN["ModelInterface.train / evaluate / export"]
        DEPLOY["InferencePipeline, Viewer & FastAPI\n(active_filters, -f, POST /api/settings)"]
    end

    RM --> BREG
    RF --> FREG
    BREG --> CFG --> TRAIN
    BREG --> DEPLOY
    FREG --> DEPLOY
```

---

## 1. Registering Custom Backbones (`@register_backbone`)

`@register_backbone`, `@register_classifier`, and `@register_detector` are exported directly from `vision_trains`:

```python
import vision_trains
# Equivalent imports:
from vision_trains import register_backbone, register_classifier, register_detector
```

### Signature & Parameter Injection

```python
@vision_trains.register_backbone(
    name: str,
    task: TaskType | str = "classification",  # "classification" | "detection"
    builder: Callable[..., nn.Module] | None = None,
    *,
    overwrite: bool = False,
)
```

Your builder function must return a `torch.nn.Module`. `vision-trains` inspects your builder's signature and **only passes the arguments it declares**, chosen from:

| Parameter | Passed For | Meaning |
| --- | --- | --- |
| `num_classes: int` | Classifiers & Detectors | Number of foreground classes (`ModelConfig.num_classes`) |
| `weights: str | None` | Classifiers & Detectors | Value of `ModelConfig.weights` |
| `image_mean: list[float] | None` | Detectors | Channel mean from `PreprocessingConfig` |
| `image_std: list[float] | None` | Detectors | Channel std from `PreprocessingConfig` |

You can omit any parameter you don't need (e.g., `def build(num_classes: int): ...`), or accept `**kwargs`.

### Example A: Custom Classifier (`@register_backbone` or `@register_classifier`)

```python
import torch
from torch import nn
import vision_trains
from vision_trains.core import ModelInterface
from vision_trains.data_structures import ModelConfig, PipelineConfig


@vision_trains.register_backbone("my_tiny_cnn", task="classification")
# Equivalent shortcut: @vision_trains.register_classifier("my_tiny_cnn")
def build_tiny_cnn(num_classes: int, weights: str | None = None) -> nn.Module:
    model = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(32, num_classes),
    )
    if weights is not None:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model


# Now valid in ModelConfig, PipelineConfig, ExportConfig, and InferenceConfig!
model_cfg = ModelConfig(backbone="my_tiny_cnn", num_classes=7, weights=None)
```

### Example B: Custom Detector (`@register_backbone(..., task="detection")` or `@register_detector`)

Custom detectors follow the TorchVision detection contract:
- During **training** (`targets is not None`), `forward(images, targets)` returns a `dict[str, torch.Tensor]` of loss terms.
- During **inference** (`targets is None`), `forward(images)` returns a `list[dict[str, torch.Tensor]]` with `"boxes"` (`[N, 4]` XYXY), `"labels"` (`[N]`, 1-indexed foreground IDs, `0` = background), and `"scores"` (`[N]`).

```python
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import vision_trains


@vision_trains.register_detector("custom_fasterrcnn")
# Equivalent: @vision_trains.register_backbone("custom_fasterrcnn", task="detection")
def build_custom_detector(
    num_classes: int,
    weights: str | None = None,
    image_mean: list[float] | None = None,
    image_std: list[float] | None = None,
):
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=weights,
        image_mean=image_mean,
        image_std=image_std,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model
```

### Direct Registration & Overwriting

All registration decorators also work as direct function calls, and reject duplicate names unless `overwrite=True`:

```python
vision_trains.register_backbone("my_tiny_cnn", task="classification", builder=build_tiny_cnn, overwrite=True)
```

---

## 2. Registering Custom Frame Filters (`@register_filter`)

Custom real-time frame filters take a BGR `uint8` NumPy array of shape `(H, W, 3)` and return a BGR `uint8` array of shape `(H, W, 3)`:

```python
import cv2
import numpy as np
import vision_trains
from vision_trains.core.inference import apply_filters, available_filters


@vision_trains.register_filter("warm_boost")
def warm_boost(frame_bgr: np.ndarray) -> np.ndarray:
    out = frame_bgr.copy()
    out[:, :, 2] = np.clip(out[:, :, 2].astype(np.int16) + 35, 0, 255).astype(np.uint8)
    return out


@vision_trains.register_filter("vignette")
def vignette(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    kx = cv2.getGaussianKernel(w, w * 0.45)
    ky = cv2.getGaussianKernel(h, h * 0.45)
    mask = ky @ kx.T
    mask = (mask / mask.max())[:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * mask, 0, 255).astype(np.uint8)


# Available immediately alongside built-in filters
assert "warm_boost" in available_filters()
filtered = apply_filters(frame_bgr, ["warm_boost", "grayscale"])
```

Once registered in your Python process, custom filter names work seamlessly in:
- `InferenceConfig(active_filters=["warm_boost", "grayscale"], ...)`
- `InferencePipeline.update_settings(active_filters=["warm_boost"])`
- Browser UI filter buttons (`deploy --stream-to-browser`) and `POST /api/settings`
- Replacing a built-in filter implementation via `@vision_trains.register_filter("grayscale", overwrite=True)`

!!! note "Using Custom Plugins with YAML & CLI"
    Because Python must execute the `@register_backbone` / `@register_filter` decorators before `PipelineConfig` or `InferenceConfig` validates your YAML, import the module defining your plugins in your entrypoint script before calling `ModelInterface` or `vision_trains.__main__.cli()`.

---

## 3. Complete `vision_trains.registry` Reference

| Function | Signature | Description |
| --- | --- | --- |
| `register_backbone` | `(name, task="classification", builder=None, *, overwrite=False)` | Register a custom classifier or detector backbone. |
| `register_classifier` | `(name, builder=None, *, overwrite=False)` | Shorthand to register a custom classification backbone. |
| `register_detector` | `(name, builder=None, *, overwrite=False)` | Shorthand to register a custom object detection backbone. |
| `unregister_backbone` | `(name) -> bool` | Remove a registered custom backbone; returns `True` if removed. |
| `get_backbone_builder` | `(name, task=None) -> BackboneBuilder | None` | Look up a registered custom backbone builder by name. |
| `list_custom_backbones` | `(task=None) -> list[str]` | List sorted custom backbone names, optionally filtered by task. |
| `is_classifier_backbone` | `(backbone) -> bool` | Return `True` for any built-in or custom-registered classifier backbone. |
| `is_detector_backbone` | `(backbone) -> bool` | Return `True` for any built-in or custom-registered detector backbone. |
| `is_registered_backbone` | `(name) -> bool` | Return `True` if `name` is in the custom classifier or detector registry. |
| `register_filter` | `(name, fn=None, *, overwrite=False)` | Register a custom BGR frame filter `(np.ndarray) -> np.ndarray`. |
| `unregister_filter` | `(name) -> bool` | Remove a registered custom frame filter; returns `True` if removed. |
| `get_custom_filter` | `(name) -> FilterCallable | None` | Look up a registered custom filter callable by name. |
| `list_custom_filters` | `() -> list[str]` | List sorted custom frame filter names. |
| `is_registered_filter` | `(name) -> bool` | Return `True` for any built-in `FilterType` or registered custom filter. |
| `clear_registries` | `() -> None` | Clear all custom backbones and filters (useful in unit test fixtures). |
