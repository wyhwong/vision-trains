# End-to-End Tutorial Overview

This hands-on tutorial walks through the **entire `vision-trains` lifecycle** in a single workspace using a compact (~35 MB) real-world dataset of everyday indoor/desk objects (`bed`, `book`, `bottle`, `cell phone`, `chair`, `cup`, `laptop`) and fast MobileNetV3 models that run comfortably even on CPU.

```mermaid
flowchart LR
    S1["Step 1\nDataset Download\n(~35 MB COCO)"] --> S2["Step 2\nTrain 3 Models\n(Det x2 + Cls)"]
    S2 --> S3["Step 3\nEvaluate, Error Analysis\n& TensorBoard"]
    S3 --> S4["Step 4\nDeploy All 4 Modes\n& Export ONNX"]
```

---

## Tutorial Roadmap

| Step | Page | What You Will Do |
| --- | --- | --- |
| **Step 1** | [Dataset Preparation](1-dataset.md) | Download ~120 real COCO photos, build detection & classification splits, and inspect class mappings and RGB stats. |
| **Step 2** | [Training Models](2-training.md) | Train 3 compact models: a 7-class detector, an object-only detector (`ignore_dataset_mapping: true`), and an imbalanced-aware 7-class classifier. |
| **Step 3** | [Evaluation, Error Analysis & TensorBoard](3-evaluation-and-monitoring.md) | Run evaluation with Grad-CAM heatmaps, PR curves, misclassification / FP-FN galleries, and compare all 6 runs side by side in TensorBoard. |
| **Step 4** | [Real-Time Deployment & Export](4-deployment-and-export.md) | Experience all 4 deployment modes (class-mapped detector, object-only detector, object-only detector + classifier, and full-image classifier) across OpenCV, `--stream-to-browser`, FastAPI, and headless CLI, plus ONNX export. |

---

## Prerequisites & Workspace Setup

Install `vision-trains` with the optional `inference` extra (for OpenCV, FastAPI, and browser streaming) and `tensorboard`:

=== "With `uv` (Recommended)"

    ```bash
    uv venv --python 3.12
    source .venv/bin/activate
    uv pip install "vision-trains[inference]" tensorboard
    ```

=== "From a local clone"

    ```bash
    cd src
    uv sync --extra inference
    uv pip install tensorboard
    source .venv/bin/activate
    ```

Create a clean working directory for all tutorial files:

```bash
mkdir -p tutorial_workspace/configs
cd tutorial_workspace
```

Continue to **[Step 1: Dataset Preparation](1-dataset.md)**.
