# Configuration Schema

All YAML configurations are validated at startup by Pydantic v2 (`PipelineConfig`, `InferenceConfig`, and `ExportConfig`). For an easy-to-follow visual overview of how these sections connect, see the [Visual Pipeline Configuration Guide](../guides/pipeline-configuration.md).

---

## 1. Pipeline Configuration (`PipelineConfig`)

### Top-Level Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `task` | Machine learning task | `str` | `"classification"` | `classification`, `detection` |
| `enable_training` | Enable training phase | `bool` | *Required* | `true`, `false` |
| `enable_evaluation` | Enable evaluation phase | `bool` | *Required* | `true`, `false` |

### Model Parameters (`model` / `evaluation.models[*]`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `backbone` | Model architecture | `str` | *Required* | 80 TorchVision classifiers, 9 TorchVision detectors, or custom `@register_backbone` name |
| `num_classes` | Number of classes (foreground classes for detection) | `int` | *Required* | Positive integer |
| `weights` | Pretrained TorchVision weights (`null` for random init) | `str | null` | `"DEFAULT"` | TorchVision weights tag or `null` |
| `checkpoint_path` | Path to an existing `.ckpt` file | `str | null` | `null` | Valid `.ckpt` file path |

### Dataloader Parameters (`dataloader`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `batch_size` | Samples per batch | `int` | *Required* | Positive integer |
| `num_workers` | DataLoader worker processes | `int` | `0` | Non-negative integer |
| `use_weighted_sampler` | Use inverse-frequency `WeightedRandomSampler` for imbalanced training splits | `bool` | `false` | `true`, `false` |
| `ignore_dataset_mapping` | Detection only: collapse all COCO categories into `{"object": 0}` (requires `num_classes: 1`) | `bool` | `false` | `true`, `false` |

### Preprocessing Parameters (`preprocessing`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `mean` | Per-channel RGB mean | `list[float]` | *Required* | 3 floats |
| `std` | Per-channel RGB standard deviation | `list[float]` | *Required* | 3 floats |
| `resize_config` | Resize & padding configuration | `ResizeConfig` | *Required* | See below |
| `spatial_config` | Optional spatial augmentations | `SpatialTransformConfig | null` | `null` | See below |
| `color_config` | Optional color augmentations | `ColorTransformConfig | null` | `null` | See below |

#### Resize (`preprocessing.resize_config`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `width` | Target image width | `int` | *Required* | Positive integer |
| `height` | Target image height | `int` | *Required* | Positive integer |
| `interpolation` | Resize interpolation mode | `str` | `"bicubic"` | `nearest`, `nearest_exact`, `bilinear`, `bicubic` |
| `padding` | Padding placement (required when `maintain_aspect_ratio: true`) | `str | null` | `null` | `top_left`, `top_right`, `bottom_left`, `bottom_right`, `center` |
| `maintain_aspect_ratio` | Preserve aspect ratio with zero-padding | `bool` | `false` | `true`, `false` |

#### Spatial Augmentation (`preprocessing.spatial_config`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `hflip_prob` | Horizontal flip probability | `float` | *Required* | `[0.0, 1.0]` |
| `vflip_prob` | Vertical flip probability | `float` | *Required* | `[0.0, 1.0]` |
| `max_rotate_in_degree` | Maximum random rotation angle | `float` | `0.0` | `[0.0, 180.0]` |
| `allow_center_crop` | Enable center crop to `(height, width)` | `bool` | `false` | `true`, `false` |
| `allow_random_crop` | Enable random crop to `(height, width)` | `bool` | `false` | `true`, `false` |

#### Color Augmentation (`preprocessing.color_config`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `allow_gray_scale` | Convert images to 3-channel grayscale | `bool` | *Required* | `true`, `false` |
| `allow_random_color` | Apply random brightness & hue jitter | `bool` | *Required* | `true`, `false` |

### Optimizer & Scheduler (`training.optimizer`, `training.scheduler`)

#### Optimizer

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `name` | Optimizer type | `str` | *Required* | `sgd`, `rmsprop`, `adam`, `adamw` |
| `lr` | Initial learning rate | `float` | *Required* | Positive float |
| `weight_decay` | L2 regularization weight decay | `float` | `0.0` | Non-negative float |
| `momentum` | Momentum (`sgd`, `rmsprop`) | `float | null` | `null` | Non-negative float |
| `alpha` | Smoothing constant (`rmsprop`) | `float | null` | `null` | Non-negative float |
| `betas` | Running average coefficients (`adam`, `adamw`) | `[float, float] | null` | `null` | Non-negative floats |

#### Scheduler

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `name` | Learning rate scheduler | `str` | *Required* | `step`, `cosine` |
| `step_size` | Period of LR decay (`step`) | `int | null` | `null` | Positive integer |
| `gamma` | Multiplicative LR decay factor (`step`) | `float | null` | `null` | Non-negative float |
| `lr_min` | Minimum learning rate (`cosine`) | `float | null` | `null` | Non-negative float |

### Training Parameters (`training`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `name` | Experiment name | `str` | *Required* | Any string |
| `num_epochs` | Maximum training epochs | `int` | *Required* | Positive integer |
| `trainset_dir` | Path to training dataset directory | `str` | *Required* | Existing directory |
| `valset_dir` | Path to validation dataset directory | `str` | *Required* | Existing directory |
| `testset_dir` | Optional path to test dataset directory | `str | null` | `null` | Existing directory |
| `device` | Lightning accelerator | `str` | `"cuda"` | `cpu`, `cuda`, `mps`, `auto` |
| `max_num_hrs` | Optional training wall-clock time budget in hours | `float | null` | `null` | Non-negative float |
| `criterion` | Validation metric monitored for early stopping & best checkpoint | `str` | `"loss"` | `loss`, `accuracy`, `f1` (classification), `map` (detection) |
| `validate_every` | Validation interval in epochs | `int` | `1` | Positive integer |
| `save_every` | Periodic checkpoint interval in epochs | `int` | `3` | Positive integer |
| `patience` | Early stopping patience | `int` | `5` | Positive integer |
| `random_seed` | Reproducibility seed | `int` | `42` | Positive integer |
| `precision` | Floating-point precision | `int | str` | `32` | `64`, `32`, `16`, `"64-true"`, `"32-true"`, `"16-mixed"`, `"bf16-mixed"` |
| `score_threshold` | Detection score threshold for TensorBoard overlays | `float` | `0.5` | `[0.0, 1.0]` |
| `iou_threshold` | IoU threshold for detection per-class AP and PR curves | `float` | `0.5` | `[0.0, 1.0]` |
| `loss_type` | Classification loss override (`null` uses `cross_entropy`) | `str | null` | `null` | `cross_entropy`, `focal`, `null` |
| `label_smoothing` | Label smoothing factor for classification losses | `float` | `0.0` | `[0.0, 1.0)` |
| `focal_gamma` | Focusing parameter $\gamma$ when `loss_type: focal` | `float` | `2.0` | Non-negative float |
| `class_weights` | Per-class loss weights for classification | `list[float] | "auto" | null` | `null` | Positive floats, `"auto"`, or `null` |
| `mixup_alpha` | Beta distribution $\alpha$ for MixUp (`0.0` disables) | `float` | `0.0` | Non-negative float |
| `cutmix_alpha` | Beta distribution $\alpha$ for CutMix (`0.0` disables) | `float` | `0.0` | Non-negative float |
| `export_last_as_onnx` | Export `last.ckpt` to ONNX after training | `bool` | `false` | `true`, `false` |
| `export_best_as_onnx` | Export `best.ckpt` to ONNX after training | `bool` | `false` | `true`, `false` |

### Evaluation Parameters (`evaluation`)

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `name` | Evaluation experiment name | `str` | *Required* | Any string |
| `evalset_dir` | Path to evaluation dataset directory | `str` | *Required* | Existing directory |
| `models` | One or more models/checkpoints to evaluate | `list[ModelConfig]` | *Required* | List of `ModelConfig` |
| `device` | Lightning accelerator | `str` | `"cuda"` | `cpu`, `cuda`, `mps`, `auto` |
| `precision` | Floating-point precision | `int | str` | `32` | `64`, `32`, `16`, `"64-true"`, `"32-true"`, `"16-mixed"`, `"bf16-mixed"` |
| `random_seed` | Reproducibility seed | `int` | `42` | Positive integer |
| `score_threshold` | Detection score threshold for overlays & error analysis | `float` | `0.5` | `[0.0, 1.0]` |
| `iou_threshold` | IoU threshold for detection AP, PR curves, and FP/FN matching | `float` | `0.5` | `[0.0, 1.0]` |
| `enable_explainability` | Generate Grad-CAM visual grids (`gradcam_<backbone>.png`) | `bool` | `false` | `true`, `false` |
| `enable_error_analysis` | Save PR curves, top-K error gallery, and JSON error report | `bool` | `false` | `true`, `false` |
| `explainability_num_samples` | Max evaluated samples rendered in the Grad-CAM grid | `int` | `8` | Positive integer |
| `error_analysis_top_k` | Max worst misclassifications / error frames in the gallery | `int` | `16` | Positive integer |
| `gradcam_target_layer` | Dotted PyTorch module path for Grad-CAM (`null` auto-picks last `Conv2d`) | `str | null` | `null` | Module name or `null` |

---

## 2. Deployment Configuration (`InferenceConfig`)

Used by `vision-trains deploy` and `vision-trains deploy-headless`. At least one of `detector` or `classifier` must be provided (with its matching `*_preprocessing` block).

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `detector` | Optional Stage-1 object detector config | `ModelConfig | null` | `null` | Detector `ModelConfig` or `null` |
| `classifier` | Optional Stage-2 (or full-frame) classifier config | `ModelConfig | null` | `null` | Classifier `ModelConfig` or `null` |
| `detector_preprocessing` | Preprocessing for detector (required if `detector` set) | `PreprocessingConfig | null` | `null` | `PreprocessingConfig` or `null` |
| `classifier_preprocessing` | Preprocessing for classifier (required if `classifier` set) | `PreprocessingConfig | null` | `null` | `PreprocessingConfig` or `null` |
| `source` | Single camera index, RTSP/HTTP URL, video file, or image dir | `int | str` | `0` | Non-negative int or non-empty str |
| `sources` | Optional list of multiple sources (overrides `source` when set) | `list[int | str] | null` | `null` | Non-empty list of sources |
| `loop_media` | Loop local video files or image folders at EOF | `bool` | `false` | `true`, `false` |
| `device` | Inference accelerator | `str` | `"auto"` | `auto`, `cpu`, `cuda`, `mps` |
| `score_threshold` | Detection confidence threshold | `float` | `0.5` | `[0.0, 1.0]` |
| `detector_labels` | Optional mapping `{1: "bottle", 2: "cup", ...}` or `{0: "object"}` for object-only detectors | `dict[int, str] | null` | `null` | Int-to-string class map |
| `classifier_labels` | Optional mapping `{0: "bed", 1: "book", ...}` | `dict[int, str] | null` | `null` | 0-indexed class map |
| `active_filters` | Ordered list of frame filters applied at startup | `list[str]` | `[]` | Built-in `FilterType` or `@register_filter` names |
| `apply_filters_to_model` | Feed filtered frames to models (`false` = display only) | `bool` | `false` | `true`, `false` |
| `show_overlays` | Draw bounding boxes, labels, track IDs, and duration | `bool` | `true` | `true`, `false` |
| `show_hud` | Render top telemetry HUD bar | `bool` | `true` | `true`, `false` |
| `window_name` | Native OpenCV window title / browser page title | `str` | `"vision-trains"` | Any string |
| `host` | FastAPI / browser stream bind address | `str` | `"127.0.0.1"` | IP/hostname |
| `port` | FastAPI / browser stream port | `int` | `8000` | `1–65535` |
| `max_fps` | Optional frame-rate cap | `float | null` | `null` | Positive float or `null` |
| `headless` | Disable GUI/browser window (set automatically by `deploy-headless`) | `bool` | `false` | `true`, `false` |
| `stream_to_browser` | Stream MJPEG video & controls to browser instead of OpenCV | `bool` | `false` | `true`, `false` |
| `jpeg_quality` | JPEG quality used by `/video_feed` when `stream_to_browser: true` | `int` | `80` | `1–100` |
| `enable_query_endpoints` | Mount `/api/v1/inference` JSON query routers | `bool` | `false` | `true`, `false` |
| `tracker_iou_threshold` | Minimum IoU for matching tracks across frames | `float` | `0.3` | `[0.0, 1.0]` |
| `tracker_max_missed_frames` | Consecutive unmatched frames before expiring a track | `int` | `15` | Non-negative integer |

---

## 3. Export Configuration (`ExportConfig`)

Used programmatically via `ModelInterface.export(ExportConfig(...))` or via `vision-trains export`:

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| `model` | Backbone, class count, and optional `.ckpt` path | `ModelConfig` | *Required* | `ModelConfig` |
| `output_path` | Destination artifact path (`.onnx`, `.pt2`, or `.pt`) | `str` | *Required* | Non-empty file path |
| `export_format` | Target artifact format | `str` | `"onnx"` | `onnx`, `torch_export`, `quantized_dynamic` |
| `input_height` | Dummy input tensor height | `int` | `224` | Positive integer |
| `input_width` | Dummy input tensor width | `int` | `224` | Positive integer |
| `batch_size` | Dummy export batch size | `int` | `1` | Positive integer |
| `opset_version` | ONNX opset version | `int` | `18` | Positive integer |
| `dynamic_batch` | Enable dynamic batch axis on ONNX classification exports | `bool` | `true` | `true`, `false` |
| `half` | Cast weights & sample tensor to FP16 before export | `bool` | `false` | `true`, `false` |
| `device` | Device used during export (`quantized_dynamic` always uses CPU) | `str` | `"cpu"` | `cpu`, `cuda`, `mps` |
| `image_mean` | Optional detector channel mean | `list[float] | null` | `null` | 3 floats or `null` |
| `image_std` | Optional detector channel std | `list[float] | null` | `null` | 3 floats or `null` |
