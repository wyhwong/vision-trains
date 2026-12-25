# vision-trains

**A YAML-driven PyTorch & Lightning framework for image classification, object detection, and real-time deployment.**

`vision-trains` provides a lightweight, configuration-first tool for fine-tuning modern TorchVision (or custom-registered) vision models — inspired by NVIDIA TAO, with strict Pydantic v2 schema validation, bounding-box-aware `torchvision.transforms.v2` augmentations, Grad-CAM explainability, error analysis, multi-format model export, and live OpenCV / browser deployment.

> **Goal:** Get your config ready, get your dataset ready, start PyTorch training — with zero boilerplate code.

---

## Key Features

- **Two Vision Tasks:** First-class support for **Image Classification** (`ImageFolder`) and **Object Detection** (COCO JSON) under a unified YAML pipeline and Python interface.
- **89 Built-In Architectures + Custom Plugin Registry:** All 80 TorchVision classification backbones, 9 object detectors, plus `@register_backbone` / `@register_filter` decorators for custom PyTorch models and OpenCV filters.
- **Imbalanced Data & Regularization:** Built-in `FocalLoss`, label smoothing, automatic `class_weights`, inverse-frequency `WeightedRandomSampler`, MixUp, CutMix, and macro F1 checkpointing.
- **Explainability & Error Analysis:** One-flag **Grad-CAM** visual heatmaps, per-class Precision-Recall curves, misclassification / FP-FN galleries, and structured JSON reports.
- **Real-Time Deployment (`deploy` & `deploy-headless`):** Single-stage (`detector_only` / `classifier_only`) or two-stage pipelines over single or multiple cameras, RTSP streams, video files, and image folders — rendered via a native OpenCV window, `--stream-to-browser` MJPEG UI, or headless FastAPI JSON query endpoints with persistent object tracking.
- **Production Export & Profiling:** Export checkpoints to **ONNX**, **`torch.export` (`.pt2`)**, or **INT8 dynamic quantized** weights via `vision-trains export`, and profile runs with `pyinstrument`.

---

## End-to-End Workflow

```mermaid
flowchart LR
    A["YAML Config\n(or Built-In Preset)"] --> B["Pydantic v2\nValidation"]
    B --> C["Preprocessor v2\n(BBox-Aware)"]
    C --> D{"task"}
    D -->|"classification"| E["ImageDataloader\n(+ Weighted Sampler)"]
    D -->|"detection"| F["DetectionDataloader\n(COCO JSON)"]
    E --> G["ClassifierModel\n(CE / Focal / MixUp)"]
    F --> H["DetectorModel\n(mAP@50:95)"]
    G --> I["Lightning Trainer\nTensorBoard / Grad-CAM\nError Analysis"]
    H --> I
    I --> J["vision-trains export\nONNX | torch.export | INT8"]
    I --> K["vision-trains deploy\nOpenCV | Browser | Headless API"]
```

---

## Explore the Documentation

| Track | Start Here | What You'll Find |
| --- | --- | --- |
| **Getting Started** | [Installation](getting-started/installation.md) · [Quick Start](getting-started/quickstart.md) | Environment setup (`uv` / `pip`) and minimal starter YAML configs. |
| **Hands-On Tutorial** | [End-to-End Tutorial](tutorials/index.md) | 4-step walkthrough on a ~35 MB real dataset: dataset download → 3 model trainings → Grad-CAM, error analysis & TensorBoard → all 4 deployment modes & ONNX export. |
| **Training & Guides** | [Visual Pipeline Config](guides/pipeline-configuration.md) · [Classification](guides/classification.md) · [Detection](guides/detection.md) | Core YAML pipelines, imbalanced-data training, object-only `ignore_dataset_mapping`, [Explainability & Error Analysis](guides/diagnostics.md), [TensorBoard & Profiling](guides/monitoring-and-profiling.md), [Model Export](guides/export.md), and [Plugin Registry](guides/plugin-registry.md). |
| **Real-Time Deployment** | [Deployment Overview](guides/deployment/index.md) · [API & Filters](guides/deployment/api-and-filters.md) | Dedicated guides for all 4 inference modes: [1. Detector Class-Mapped](guides/deployment/detector-with-classes.md), [2. Detector Object-Only](guides/deployment/detector-object-only.md), [3. Detector + Classifier](guides/deployment/detector-and-classifier.md), and [4. Classifier Only](guides/deployment/classifier-only.md). |
| **Reference** | [CLI](reference/cli.md) · [Config Schema](reference/configuration.md) · [Python API](reference/python-api.md) · [Architecture & UML](reference/architecture.md) | Complete command flags, Pydantic schemas, exported Python functions/classes, and separated Mermaid UML diagrams. |
