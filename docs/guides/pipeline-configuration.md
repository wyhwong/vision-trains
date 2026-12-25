# Visual Pipeline Configuration Guide

Every training, evaluation, and deployment run in `vision-trains` is driven by a **declarative YAML configuration** validated at startup by Pydantic v2. This page gives you a visual map of how every YAML section connects together before you dive into the full [Configuration Schema](../reference/configuration.md).

---

## 1. Anatomy of a `pipeline.yml` File

A training/evaluation config (`PipelineConfig`) has **always-required core blocks** plus **two conditional blocks** activated by `enable_training` and `enable_evaluation`:

```mermaid
flowchart TD
    ROOT["pipeline.yml (PipelineConfig)"]

    ROOT --> CORE["Core Settings (Always Required)"]
    ROOT --> TRN_GATE{"enable_training: true?"}
    ROOT --> EVL_GATE{"enable_evaluation: true?"}

    CORE --> TASK["task: classification | detection"]
    CORE --> DL["dataloader: batch_size, num_workers, use_weighted_sampler, ignore_dataset_mapping"]
    CORE --> PREP["preprocessing: mean, std, resize_config, spatial_config?, color_config?"]

    TRN_GATE -->|Yes| MOD["model: backbone, num_classes, weights, checkpoint_path?"]
    TRN_GATE -->|Yes| TRN["training: epochs, criterion, loss/imbalance, trainset_dir, valset_dir"]
    TRN --> OPT["optimizer: sgd | rmsprop | adam | adamw"]
    TRN --> SCH["scheduler: step | cosine"]
    TRN_GATE -.->|No| TRN_SKIP["model & training ignored"]

    EVL_GATE -->|Yes| EVL["evaluation: evalset_dir, models list, Grad-CAM & error analysis"]
    EVL_GATE -.->|No| EVL_SKIP["evaluation ignored"]

    style CORE fill:#1e3a5f,stroke:#60a5fa,color:#f8fafc
    style MOD fill:#14532d,stroke:#4ade80,color:#f8fafc
    style TRN fill:#14532d,stroke:#4ade80,color:#f8fafc
    style OPT fill:#14532d,stroke:#4ade80,color:#f8fafc
    style SCH fill:#14532d,stroke:#4ade80,color:#f8fafc
    style EVL fill:#4c1d95,stroke:#c084fc,color:#f8fafc
```

!!! tip "Start From a Built-In Preset Instead of Writing YAML From Scratch"
    Export any starter template and customize only the dataset paths and class count:
    ```bash
    vision-trains preset list
    vision-trains preset export --name classification_imbalanced -o pipeline.yml
    ```

---

## 2. How `task` Routes Your Entire Pipeline

Changing the single `task:` field automatically selects the dataset loader, augmentation behavior, model architecture, default loss function, and valid validation criteria:

```mermaid
flowchart LR
    T{"task"}

    T -->|"classification"| C_DS["ImageFolder (train/class_a/*.jpg)"]
    C_DS --> C_MOD["ClassifierModel (80 TorchVision + custom)"]
    C_MOD --> C_LOSS["Loss: cross_entropy (default) or focal"]
    C_LOSS --> C_CRIT["Criterion: loss | accuracy | f1"]

    T -->|"detection"| D_DS["COCO JSON (annotations.json + images/)"]
    D_DS --> D_MOD["DetectorModel (9 TorchVision + custom)"]
    D_MOD --> D_LOSS["Internal detector losses + bbox v2 transforms"]
    D_LOSS --> D_CRIT["Criterion: loss | map"]
```

---

## 3. Interactive Annotated YAML Walkthrough

Click the **`+`** annotations on the right side of the YAML below to see what each block controls and which constraints apply:

```yaml
task: classification           # (1)!
enable_training: true          # (2)!
enable_evaluation: true        # (3)!

dataloader:
  batch_size: 16
  num_workers: 4
  use_weighted_sampler: true   # (4)!

preprocessing:
  mean: [0.485, 0.456, 0.406]  # (5)!
  std: [0.229, 0.224, 0.225]
  resize_config:
    width: 224
    height: 224
    interpolation: bilinear
    maintain_aspect_ratio: true
    padding: center            # (6)!
  spatial_config:
    hflip_prob: 0.5
    vflip_prob: 0.0
    max_rotate_in_degree: 10.0
  color_config:
    allow_gray_scale: false
    allow_random_color: true

model:
  backbone: mobilenet_v3_small # (7)!
  num_classes: 7               # (8)!
  weights: DEFAULT
  checkpoint_path: null

training:
  name: bedroom-experiment
  num_epochs: 15
  device: auto
  precision: 32
  criterion: f1                # (9)!
  loss_type: focal             # (10)!
  focal_gamma: 2.0
  class_weights: auto
  label_smoothing: 0.05
  mixup_alpha: 0.2
  trainset_dir: ./dataset/train
  valset_dir: ./dataset/val
  random_seed: 42              # (11)!
  export_best_as_onnx: true
  optimizer:
    name: adamw                # (12)!
    lr: 0.001
    weight_decay: 0.0001
    betas: [0.9, 0.999]
  scheduler:
    name: cosine               # (13)!
    lr_min: 0.00001

evaluation:
  name: bedroom-experiment
  evalset_dir: ./dataset/val
  device: auto
  random_seed: 42
  enable_explainability: true  # (14)!
  enable_error_analysis: true  # (15)!
  models:
    - backbone: mobilenet_v3_small
      num_classes: 7
      weights: null
      checkpoint_path: ./output/train-bedroom-experiment/best.ckpt
```

1. Choose `classification` (default) or `detection`.
2. When `true`, both `model` and `training` are required. When `false`, they are ignored.
3. When `true`, `evaluation` is required. You can run evaluation-only by setting `enable_training: false`.
4. Builds an inverse-frequency `WeightedRandomSampler` automatically from your training split (great for imbalanced classes).
5. Run `vision-trains compute-mean-and-std -d ./dataset/train` to compute dataset-specific RGB channel stats.
6. **Cross-field rule:** `padding` (`center`, `top_left`, `top_right`, `bottom_left`, `bottom_right`) is **required** when `maintain_aspect_ratio: true`, and must be `null` when `maintain_aspect_ratio: false`.
7. Any of the 89 built-in TorchVision backbones **or** a custom model registered via `@vision_trains.register_backbone(...)`.
8. For `detection`, set `num_classes` to **foreground classes only** — class `0` (`__background__`) is added automatically.
9. Metric monitored by `ModelCheckpoint` (saves `best.ckpt`) and `EarlyStopping`. Use `loss`, `accuracy`, or `f1` for classification; `loss` or `map` for detection.
10. Imbalanced-data options (`loss_type`, `class_weights: auto`, `mixup_alpha`, `cutmix_alpha`, `label_smoothing`) apply to classification tasks.
11. **Cross-field rule:** When both `enable_training` and `enable_evaluation` are `true`, `training.random_seed` and `evaluation.random_seed` must match.
12. **Optimizer parameter guard:** `adam`/`adamw` accept `betas` (not `momentum`/`alpha`); `sgd` accepts `momentum` (not `betas`/`alpha`); `rmsprop` accepts `momentum` & `alpha` (not `betas`).
13. **Scheduler parameter guard:** `cosine` requires `lr_min` only; `step` requires `step_size` and `gamma` only.
14. Generates **Grad-CAM** heatmaps (`gradcam_<backbone>.png`) by hooking the last `Conv2d` layer (or `gradcam_target_layer`).
15. Saves per-class Precision-Recall curves, a top-K misclassification (or FP/FN) visual gallery, and a structured JSON error report.

---

## 4. Cross-Field Validation Rules at a Glance

Pydantic catches misconfigurations immediately before any weights or images are loaded:

```mermaid
flowchart LR
    subgraph Resize["Resize & Padding Rule"]
        R1["maintain_aspect_ratio: true"] -->|"requires"| R2["padding != null"]
        R3["maintain_aspect_ratio: false"] -->|"requires"| R4["padding: null"]
    end

    subgraph Optim["Optimizer & Scheduler Guards"]
        O1["sgd"] --> O1P["lr, weight_decay, momentum?"]
        O2["rmsprop"] --> O2P["lr, weight_decay, momentum?, alpha?"]
        O3["adam / adamw"] --> O3P["lr, weight_decay, betas?"]
        S1["step"] --> S1P["step_size + gamma"]
        S2["cosine"] --> S2P["lr_min"]
    end

    subgraph Sync["Task & Seed Consistency"]
        K1["task == detection"] --> K1R["detector backbone + criterion in (loss, map)\n(ignore_dataset_mapping: true requires num_classes == 1)"]
        K2["task == classification"] --> K2R["classifier backbone + criterion in (loss, accuracy, f1)"]
        K3["train + eval enabled"] --> K3R["training.random_seed == evaluation.random_seed"]
    end
```

---

## 5. Anatomy of a Deployment Config (`inference.yml`)

Real-time deployment uses `InferenceConfig`, which lets you mix **any input source**, **single-stage or two-stage models**, **built-in or custom filters**, and **3 output targets**:

```mermaid
flowchart LR
    subgraph Inputs["1. Media Inputs"]
        SRC["source: 0 | rtsp://... | video.mp4 | ./images/"]
        MSRC["sources: [0, rtsp://cam2] (Multi-Source Grid)"]
    end

    subgraph Modes["2. Model Mode (At least 1 required)"]
        M1["Two-Stage: detector -> crop ROI & resize -> classifier (classifier label overrides detector)"]
        M2["Detector-Only: class-mapped OR object-only ('object')"]
        M3["Classifier-Only: full image -> classifier (no cropping)"]
    end

    subgraph Post["3. Filters & Tracking"]
        FLT["active_filters: built-in or @register_filter"]
        TRK["LightweightObjectTracker (track_id + duration_seconds)"]
    end

    subgraph Outputs["4. Output Mode"]
        O1["deploy (default): Native OpenCV Window"]
        O2["deploy --stream-to-browser: Browser MJPEG UI (/)"]
        O3["deploy-headless: Stdout JSON Lines or FastAPI JSON"]
        O4["+ --with-fastapi-endpoint: /api/v1/inference & /sources"]
    end

    Inputs --> Modes --> Post --> Outputs
```

---

## 6. From Dataset to Live Camera: Full Lifecycle

```mermaid
flowchart LR
    A["1. Prepare Dataset"] --> B["2. Inspect Stats\ncompute-mean-and-std\nget-output-mapping"]
    B --> C["3. Train & Evaluate\nvision-trains run\n(+ Grad-CAM & Error Analysis)"]
    C --> D["4. Export (Optional)\nvision-trains export\nONNX | torch.export | INT8"]
    C --> E["5. Deploy Live\nvision-trains deploy\nOpenCV | --stream-to-browser | Headless"]
```

Ready for every parameter's exact type and default? Continue to the [Configuration Schema Reference](../reference/configuration.md).
