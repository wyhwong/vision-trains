# vision-trains

[![PyPI version](https://badge.fury.io/py/vision-trains.svg)](https://pypi.org/project/vision-trains)
[![Python version](https://img.shields.io/pypi/pyversions/vision-trains)](https://pypi.org/project/vision-trains/)
[![Downloads](https://img.shields.io/pepy/dt/vision-trains)](https://github.com/wyhwong/vision-trains)
[![license](https://img.shields.io/badge/license-MIT-orange.svg)](https://github.com/wyhwong/vision-trains/blob/main/LICENSE)
[![CI](https://github.com/wyhwong/vision-trains/actions/workflows/cicd_pipeline.yml/badge.svg)](https://github.com/wyhwong/vision-trains/actions/workflows/cicd_pipeline.yml)
[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-blue)](https://wyhwong.github.io/vision-trains/)

vision-trains is a YAML-driven PyTorch & PyTorch Lightning framework to fine-tune state-of-the-art **image classification** and **object detection** models, inspired by NVIDIA TAO with flexible `torchvision.transforms.v2` augmentations, Pydantic-validated configs, ONNX/`torch.export`/INT8 export, and rich TensorBoard diagnostics.

> **Goal:** Get config ready, get dataset ready, no coding (hopefully :D), start PyTorch training.

## Requirements

- Python `>= 3.12`
- PyTorch `>= 2.15` & TorchVision `>= 0.29`

## Installation

### Using `uv` (Recommended)
```bash
uv add vision-trains

# Optional: include real-time camera/URL deployment dependencies
uv add "vision-trains[inference]"
```

### Using `pip`
```bash
pip3 install vision-trains

# Optional: include real-time camera/URL deployment dependencies
pip3 install "vision-trains[inference]"
```

### Development Setup
```bash
git clone https://github.com/wyhwong/vision-trains.git
cd vision-trains/src
uv sync --all-groups
```

## Documentation & Usage

- **Documentation Website:** [https://wyhwong.github.io/vision-trains/](https://wyhwong.github.io/vision-trains/)
- **End-to-End Tutorial (4-Step Walkthrough):** See [docs/tutorials/index.md](./docs/tutorials/index.md)
- **Real-Time Deployment (4 Mode Guides):** See [docs/guides/deployment/index.md](./docs/guides/deployment/index.md)
- **Visual Pipeline Config Guide:** See [docs/guides/pipeline-configuration.md](./docs/guides/pipeline-configuration.md)
- **Architecture & UML Diagrams:** See [docs/reference/architecture.md](./docs/reference/architecture.md)
- **CLI Reference:** See [docs/reference/cli.md](./docs/reference/cli.md)

## Quick Start

```bash
# Run classification or detection training / evaluation
python -m vision_trains run --config-path config.yml --output-dir ./output

# Run with profiling report (requires dev dependency pyinstrument)
python -m vision_trains profile --config-path config.yml --output-dir ./output

# Compute per-channel mean & std (supports ImageFolder and COCO detection datasets)
python -m vision_trains compute-mean-and-std --dir-path ./dataset

# Inspect class-to-index mapping (supports ImageFolder and COCO detection datasets)
python -m vision_trains get-output-mapping --dir-path ./dataset

# List or export quick-start preset configs (classification, detection, deployment)
python -m vision_trains preset list
python -m vision_trains preset export --name detection_fast_mobilenet --output-path config.yml

# Deploy real-time detection + classification with a native OpenCV video window (requires [inference] extra)
python -m vision_trains deploy --config-path inference.yml --source 0

# Deploy with native OpenCV video window + optional FastAPI JSON query endpoints (/api/v1/inference)
python -m vision_trains deploy --preset deploy_realtime_fast --source 0 --port 8000 --with-fastapi-endpoint

# Deploy headlessly (no GUI window): JSON-only FastAPI API or stdout JSON stream
python -m vision_trains deploy-headless --preset deploy_realtime_fast --source 0 --port 8000 --with-fastapi-endpoint
```

## After Training

Logs and checkpoints are saved in the output directory in TensorBoard format. In TensorBoard you can inspect:
- **Classification:** ROC curves, confusion matrices, sample images, learning rate/momentum/weight decay, accuracy, and loss.
- **Object Detection:** Precision-Recall curves, COCO-style mAP (`mAP@0.50:0.95`, `mAP@0.50`, `mAP@0.75`), sample images with ground-truth & predicted bounding boxes, and per-component losses.

```bash
tensorboard --logdir <output_dir>
```

![ROC curve in tensorboard](./docs/preview-tensorboard-1.png)

![Sample images and parameters](./docs/preview-tensorboard-2.png)

## Profile Report

Running with `profile` generates an interactive HTML profile report in the output directory showing time spent per function.

![Profile report](./docs/preview-profile-report.png)

## Author
[@wyhwong](https://github.com/wyhwong)
