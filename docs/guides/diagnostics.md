# Explainability & Error Analysis

Enable post-evaluation **Grad-CAM visual heatmaps** and **automated error analysis** directly inside your `evaluation` YAML block — no extra dependencies required.

```mermaid
flowchart LR
    EVAL["vision-trains run\n(enable_evaluation: true)"] --> GC["Grad-CAM\ngradcam_<backbone>.png\n+ TensorBoard Figure"]
    EVAL --> CLS_ERR["Classification Error Analysis\npr_curves_<backbone>.png\nerror_gallery_<backbone>.png\nerror_analysis_<backbone>.json"]
    EVAL --> DET_ERR["Detection Error Analysis\ndetection_error_gallery_<backbone>.png\ndetection_error_analysis_<backbone>.json"]
```

---

## Enabling Diagnostics in YAML

```yaml
evaluation:
  name: bedroom-diagnostics
  evalset_dir: ./dataset/val
  device: auto
  enable_explainability: true
  explainability_num_samples: 8
  gradcam_target_layer: null     # auto-detects last nn.Conv2d layer
  enable_error_analysis: true
  error_analysis_top_k: 16
  models:
    - backbone: mobilenet_v3_small
      num_classes: 7
      weights: null
      checkpoint_path: ./output/train-bedroom-classifier/best.ckpt
```

---

## Generated Artifacts

### Classification (`task: classification`)

| Setting | Output Files (under `<output_dir>/eval-<name>/<timestamp>/`) | Details |
| --- | --- | --- |
| `enable_explainability: true` | `gradcam_<backbone>.png` + TensorBoard `Explainability/GradCAM` | Hooks the last `nn.Conv2d` layer (or any dotted path passed via `gradcam_target_layer`) and overlays normalized heatmaps on evaluated images. |
| `enable_error_analysis: true` | `pr_curves_<backbone>.png`<br>`error_gallery_<backbone>.png`<br>`error_analysis_<backbone>.json` | Computes per-class precision, recall, F1, AP, and support; renders per-class Precision-Recall curves and a grid of the highest-confidence misclassifications. |

### Object Detection (`task: detection`)

| Setting | Output Files (under `<output_dir>/eval-<name>/<timestamp>/`) | Details |
| --- | --- | --- |
| `enable_error_analysis: true` | `detection_error_gallery_<backbone>.png`<br>`detection_error_analysis_<backbone>.json` | Matches predictions against ground truth at `iou_threshold` & `score_threshold`, tallies total false positives (FP) and false negatives (FN), and renders a visual gallery of the highest-error frames (green = GT, red = predictions). |

---

## Programmatic Usage

Every diagnostic utility (`GradCAM`, `save_gradcam_grid`, `save_classification_error_analysis`, `save_detection_error_analysis`) is also available directly from `vision_trains.core.model.explainability` — see the [Python API Reference](../reference/python-api.md).
