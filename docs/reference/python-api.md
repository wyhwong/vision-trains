# Python API Reference

In addition to the `vision-trains` CLI, every core workflow — presets, training, evaluation, Grad-CAM explainability, error analysis, model export, real-time streaming, object tracking, FastAPI routers, and plugin registration — is exposed as a clean Python API.

---

## 1. Top-Level Exports (`import vision_trains`)

```python
import vision_trains
```

| Export | Kind | Description |
| --- | --- | --- |
| `ModelInterface` | Class | High-level facade for training, evaluation, export, dataset stats, and deployment. |
| `register_backbone` | Decorator | Register a custom PyTorch classifier or detector backbone. |
| `register_classifier` | Decorator | Shorthand decorator for custom classifiers. |
| `register_detector` | Decorator | Shorthand decorator for custom object detectors. |
| `register_filter` | Decorator | Register a custom real-time BGR frame filter. |
| `registry` | Module | Full plugin registry management (`vision_trains.registry`). |
| `preset` | Module | Built-in quick-start configuration presets (`vision_trains.preset`). |
| `constants` | Module | All `StrEnum` types and default constants (`vision_trains.constants`). |
| `data_structures` / `configs` | Modules | All Pydantic v2 schemas (`PipelineConfig`, `InferenceConfig`, `ExportConfig`, etc.). |
| `__version__` | `str` | Installed package version string. |

See [Plugin Registry](../guides/plugin-registry.md) for detailed examples of `@register_backbone` and `@register_filter`.

---

## 2. High-Level Interface (`vision_trains.ModelInterface`)

```python
from vision_trains import ModelInterface, constants
```

| Method | Signature | Description |
| --- | --- | --- |
| `__init__` | `(preprocessing_config: PreprocessingConfig, task: TaskType = TaskType.CLASSIFICATION)` | Configure task type and `torchvision.transforms.v2` preprocessing pipeline. |
| `train` | `(training_config, model_config, dataloader_config, output_dir)` | Run Lightning training with TensorBoard logging, early stopping, checkpointing, and optional ONNX export. |
| `evaluate` | `(evaluation_config, dataloader_config, output_dir)` | Evaluate one or more checkpoints with optional Grad-CAM explainability and error analysis reports. |
| `export` *(static)* | `(export_config: ExportConfig) -> ExportResult` | Export a checkpoint or model to `onnx`, `torch_export`, or `quantized_dynamic` INT8. |
| `deploy` *(static)* | `(inference_config: InferenceConfig, max_frames: int | None = None)` | Deploy live video to a native OpenCV window (default) or browser MJPEG UI (`stream_to_browser=True`). |
| `deploy_headless` *(static)* | `(inference_config: InferenceConfig, max_frames: int | None = None)` | Run headless inference printing JSON lines or serving a FastAPI JSON API (`enable_query_endpoints=True`). |
| `compute_mean_and_std` *(static)* | `(dirpath: str) -> dict[str, list[float]]` | Compute RGB channel `{"mean": [...], "std": [...]}` for ImageFolder or COCO datasets. |
| `get_output_mapping` *(static)* | `(dirpath: str) -> dict[str, int]` | Inspect class-name to index mapping for ImageFolder or COCO datasets. |

---

## 3. Built-In Quick-Start Presets (`vision_trains.preset`)

```python
from vision_trains import preset
```

| Function | Signature | Description |
| --- | --- | --- |
| `list_presets` | `(category: str | None = None) -> list[str]` | List available preset names, optionally filtered by `"classification"`, `"detection"`, or `"deployment"`. |
| `get_preset` | `(name: str, **kwargs) -> dict[str, Any]` | Return a raw preset configuration dictionary ready to customize or serialize. |
| `get_pipeline_preset` | `(name, trainset_dir, valset_dir, num_classes=2, evalset_dir=None) -> PipelineConfig` | Build a validated `PipelineConfig` from a classification or detection preset. |
| `get_deployment_preset` | `(name="deploy_realtime_fast", source=0, det_num_classes=2, cls_num_classes=2, device="auto") -> InferenceConfig` | Build a validated `InferenceConfig` from a deployment preset. |
| `export_preset_yml` | `(name: str, output_path: str, **kwargs) -> str` | Save any preset directly to a starter YAML file. |

### Available Preset Names

| Category | Presets |
| --- | --- |
| `classification` | `classification_fast_cpu`, `classification_resnet18`, `classification_resnet50_high_acc`, `classification_imbalanced` |
| `detection` | `detection_fast_mobilenet`, `detection_fasterrcnn_resnet50`, `detection_retinanet_resnet50`, `detection_ssdlite_edge` |
| `deployment` | `deploy_realtime_fast`, `deploy_realtime_accurate`, `deploy_edge_ssdlite`, `deploy_detector_only`, `deploy_classifier_only` |

---

## 4. Real-Time Inference, Tracking & Streaming (`vision_trains.core.inference`)

Requires the optional `inference` dependency extra (`uv add "vision-trains[inference]"`).

```python
from vision_trains.core.inference import (
    InferencePipeline,
    InferenceRuntime,
    LightweightObjectTracker,
    VideoStreamReader,
    ImageDirectoryStreamReader,
    create_stream_reader,
    apply_filters,
    available_filters,
)
```

| Symbol | Role & Key Methods |
| --- | --- |
| `InferencePipeline(inference_config)` | Runs single-stage (`detector_only` / `classifier_only`) or two-stage inference + tracking + filters on single frames via `process_frame(frame_bgr, tracker=None) -> InferenceResult`. Also supports `update_settings(...)`, `get_settings()`, `reset_tracker()`, `create_tracker()`. |
| `InferenceRuntime(inference_config, ...)` | Coordinates one or more streams + per-source trackers with a shared `InferencePipeline`. Methods: `start(run_background_worker=False)`, `stop()`, `step_headless(source_id=None)`, `step_all_sources()`, `get_current_result(fresh=False, source_id=None)`, `build_query_response(...)`, `build_multi_source_query_response(...)`, `switch_source(new_source, source_id=None)`, `get_state_dict()`. |
| `LightweightObjectTracker(iou_threshold=0.3, max_missed_frames=15)` | Constant-velocity IoU + Hungarian multi-object tracker attaching `track_id`, `first_seen_at`, `last_seen_at`, `duration_seconds`, and `frames_seen` via `update(detections, now_monotonic=None, now_utc=None)`. |
| `VideoStreamReader(source=0, reconnect_delay=1.0, loop_media=False)` | Threaded latest-frame reader for cameras/RTSP/HTTP URLs, or sequential reader for local video files (context-manager supported). |
| `ImageDirectoryStreamReader(source, loop_media=False)` | Sequential BGR image reader over a directory of image files (context-manager supported). |
| `create_stream_reader(source, loop_media=False, reconnect_delay=1.0)` | Factory returning `ImageDirectoryStreamReader` for directories or `VideoStreamReader` otherwise. |
| `apply_filters(frame_bgr, filters)` / `available_filters()` | Apply an ordered sequence of built-in or `@register_filter` frame filters; list all available filter names. |
| `draw_inference_overlays` / `draw_viewer_hud` / `compose_multi_source_grid` | OpenCV rendering helpers for bounding boxes/labels, top telemetry HUD bar, and tiled multi-source grids. |
| `handle_viewer_key(key_code, runtime, show_hud)` | Process OpenCV `waitKey` hotkey presses to toggle filters, overlays, HUD, or quit. |
| `resolve_device(device)` | Resolve `"auto"` (CUDA → MPS → CPU) or an explicit device string into a `torch.device`. |
| `run_deploy_with_viewer` / `run_deploy_with_browser` / `run_headless_inference` / `run_inference_server` / `run_opencv_viewer` | Direct runner entry points underlying `ModelInterface.deploy` and `ModelInterface.deploy_headless`. |

---

## 5. Embeddable FastAPI Routers (`vision_trains.routers`)

Embed live inference query, control, health, and MJPEG stream endpoints directly inside an existing FastAPI application:

```python
from fastapi import FastAPI
from vision_trains import preset
from vision_trains.core.inference import InferenceRuntime
from vision_trains.routers import (
    create_control_router,
    create_health_router,
    create_inference_app,
    create_query_router,
    create_stream_router,
)

cfg = preset.get_deployment_preset("deploy_detector_only", source=0, device="cpu")
cfg = cfg.model_copy(update={"enable_query_endpoints": True, "stream_to_browser": True})

# Option A: Standalone ready-to-run FastAPI app
app = create_inference_app(inference_config=cfg)

# Option B: Mount individual routers into your own FastAPI service
my_app = FastAPI()
runtime = InferenceRuntime(inference_config=cfg)
my_app.include_router(create_health_router(runtime=runtime, inference_config=cfg))
my_app.include_router(create_control_router(runtime=runtime))
my_app.include_router(create_query_router(runtime=runtime))
my_app.include_router(create_stream_router(runtime=runtime, inference_config=cfg))
```

| Factory | Endpoints Mounted |
| --- | --- |
| `create_inference_app(inference_config, runtime=None, ...)` | Complete FastAPI app with lifespan startup/shutdown and conditional routers. |
| `create_health_router(runtime, inference_config)` | `GET /health` |
| `create_control_router(runtime)` | `GET /api/state`, `POST /api/settings`, `POST /api/source` |
| `create_query_router(runtime)` | `GET /api/v1/inference`, `GET /api/v1/inference/sources`, `GET /api/v1/inference/tracks`, `GET /api/v1/inference/tracks/{track_id}` |
| `create_stream_router(runtime, inference_config)` | `GET /` (browser UI), `GET /video_feed` (MJPEG stream) |

---

## 6. Models, Losses, Explainability & Export (`vision_trains.core.model`)

### Explainability & Error Analysis (`vision_trains.core.model.explainability`)

```python
import torch
from vision_trains.core.model import GradCAM
from vision_trains.core.model.explainability import find_last_conv_layer, overlay_cam_on_image

layer_name, layer = find_last_conv_layer(my_cnn)
with GradCAM(model=my_cnn, target_layer=layer) as cam_engine:
    heatmap = cam_engine.generate(img_tensor, target_class=0)  # (H, W) float32 in [0, 1]
blended_rgb = overlay_cam_on_image(rgb_uint8, heatmap, alpha=0.45)
```

| Function / Class | Description |
| --- | --- |
| `GradCAM(model, target_layer)` | Context-managed Grad-CAM engine with `.generate(input_tensor, target_class=None)` and `.close()`. |
| `find_last_conv_layer(model)` / `resolve_target_layer(model, layer_name=None)` | Locate the last `nn.Conv2d` layer or resolve an explicit dotted module path. |
| `overlay_cam_on_image(img_rgb_uint8, cam, alpha=0.45)` | Blend a `[0, 1]` heatmap onto an HWC uint8 RGB image. |
| `save_gradcam_grid(...) -> ExplainabilitySummary` | Render and save a labeled Grad-CAM image grid (+ optional TensorBoard figure). |
| `save_classification_error_analysis(...) -> ErrorAnalysisReport` | Save per-class PR curves, top-K misclassification gallery, and structured JSON report. |
| `save_detection_error_analysis(...) -> DetectionErrorReport` | Match predictions to ground truth to save FP/FN error gallery and structured JSON report. |

### Losses, MixUp/CutMix, Metrics & Export

| Symbol | Module | Description |
| --- | --- | --- |
| `ModelExporter.export(export_config) -> ExportResult` | `vision_trains.core.model` | Export classifiers/detectors to ONNX, `torch.export`, or dynamic INT8. |
| `FocalLoss(gamma=2.0, weight=None, label_smoothing=0.0)` | `vision_trains.core.model` | Multi-class focal loss supporting hard labels and soft MixUp/CutMix targets. |
| `build_classification_loss(...)` | `vision_trains.core.model.losses` | Build `SoftTargetCrossEntropy` or `FocalLoss`. |
| `apply_mixup_cutmix(x, y, num_classes, mixup_alpha=0.0, cutmix_alpha=0.0)` | `vision_trains.core.model.losses` | Batch-level MixUp / CutMix augmentation returning `(mixed_x, soft_targets)`. |
| `evaluate_detections(predictions, targets, num_classes, iou_threshold=0.5) -> DetectionMetricsResult` | `vision_trains.core.model.metrics` | Pure-Python COCO-style `mAP@0.50:0.95`, `mAP@50`, `mAP@75`, precision, recall, and per-class PR curves. |
| `compute_average_precision(recalls, precisions) -> float` | `vision_trains.core.model.metrics` | All-point interpolated Average Precision. |
| `ClassifierModel` / `DetectorModel` / `ModelFacade` | `vision_trains.core.model` | Core Lightning modules and training/evaluation orchestrator. |

---

## 7. Data Loading, Preprocessing & Utilities

| Symbol | Module | Description |
| --- | --- | --- |
| `ImageDataloader` | `vision_trains.core.loading` | `ImageFolder` classification dataloader with `WeightedRandomSampler` and `compute_class_weights()`. |
| `DetectionDataloader` / `CocoDetectionDataset` / `detection_collate_fn` | `vision_trains.core.loading` | Pure-Python COCO JSON detection dataset and `LightningDataModule`. |
| `Preprocessor` / `ResizeAndPadding` / `compute_resize_and_pad` | `vision_trains.core.preprocessing` | `torchvision.transforms.v2` preprocessing pipelines (image-only & bbox-aware). |
| `load_yml(filepath)` / `save_as_yml(filepath, content)` / `check_and_create_dir(dirpath)` | `vision_trains.utils.file` | Safe YAML I/O and directory creation helpers. |
| `get_logger(logger_name, ...)` | `vision_trains.utils.logger` | Configure rotating file + stdout logger using package formatting defaults. |
