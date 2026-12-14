# Step 3: Evaluation, Error Analysis & TensorBoard

Evaluate all three trained checkpoints with **Grad-CAM explainability** and **automated error analysis** enabled, inspect the generated failure galleries and JSON reports, and explore every training and evaluation run side by side in TensorBoard.

---

## Evaluation Configurations

Save all three evaluation YAML files under `configs/`. Notice `eval_detector_object_only.yml` also sets `ignore_dataset_mapping: true` and `num_classes: 1` so evaluation matches object-only ground truth.

=== "1. Eval Detector (Class Mapping)"

    ```yaml title="configs/eval_detector_multiclass.yml"
    task: detection
    enable_training: false
    enable_evaluation: true

    dataloader:
      batch_size: 4
      num_workers: 0
      ignore_dataset_mapping: false

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      resize_config:
        width: 320
        height: 320
        interpolation: bilinear
        padding: center
        maintain_aspect_ratio: true

    evaluation:
      name: tutorial-detector-multiclass
      evalset_dir: ./data/detection/val
      device: auto
      precision: 32
      score_threshold: 0.4
      iou_threshold: 0.5
      enable_error_analysis: true
      error_analysis_top_k: 8
      models:
        - backbone: fasterrcnn_mobilenet_v3_large_320_fpn
          num_classes: 7
          weights: null
          checkpoint_path: <DET_MULTI_CKPT>
    ```

=== "2. Eval Detector (Object-Only)"

    ```yaml title="configs/eval_detector_object_only.yml"
    task: detection
    enable_training: false
    enable_evaluation: true

    dataloader:
      batch_size: 4
      num_workers: 0
      ignore_dataset_mapping: true

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      resize_config:
        width: 320
        height: 320
        interpolation: bilinear
        padding: center
        maintain_aspect_ratio: true

    evaluation:
      name: tutorial-detector-object-only
      evalset_dir: ./data/detection/val
      device: auto
      precision: 32
      score_threshold: 0.4
      iou_threshold: 0.5
      enable_error_analysis: true
      error_analysis_top_k: 8
      models:
        - backbone: fasterrcnn_mobilenet_v3_large_320_fpn
          num_classes: 1
          weights: null
          checkpoint_path: <DET_OBJ_CKPT>
    ```

=== "3. Eval Classifier"

    ```yaml title="configs/eval_classifier.yml"
    task: classification
    enable_training: false
    enable_evaluation: true

    dataloader:
      batch_size: 16
      num_workers: 0

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      resize_config:
        width: 128
        height: 128
        interpolation: bilinear

    evaluation:
      name: tutorial-classifier
      evalset_dir: ./data/classification/val
      device: auto
      precision: 32
      enable_explainability: true
      explainability_num_samples: 8
      enable_error_analysis: true
      error_analysis_top_k: 12
      models:
        - backbone: mobilenet_v3_small
          num_classes: 7
          weights: null
          checkpoint_path: <CLS_CKPT>
    ```

Fill in the checkpoint placeholders automatically from Step 2 and run all three evaluations:

```bash
python - <<'EOF'
import glob
from pathlib import Path

replacements = {
    "<DET_MULTI_CKPT>": sorted(glob.glob("output/train-tutorial-detector-multiclass/*/best.ckpt"))[-1],
    "<DET_OBJ_CKPT>": sorted(glob.glob("output/train-tutorial-detector-object-only/*/best.ckpt"))[-1],
    "<CLS_CKPT>": sorted(glob.glob("output/train-tutorial-classifier/*/best.ckpt"))[-1],
}
for yml_path in sorted(Path("configs").glob("eval_*.yml")):
    text = yml_path.read_text(encoding="utf-8")
    for placeholder, ckpt in replacements.items():
        text = text.replace(placeholder, ckpt)
    yml_path.write_text(text, encoding="utf-8")
    print(f"Updated {yml_path}")
EOF

vision-trains run -c configs/eval_detector_multiclass.yml  -o ./output
vision-trains run -c configs/eval_detector_object_only.yml -o ./output
vision-trains run -c configs/eval_classifier.yml           -o ./output
```

---

## Inspecting Error Analysis & Grad-CAM Artifacts

Every evaluation run saves structured JSON reports and high-resolution PNG diagnostics under `./output/eval-<name>/<timestamp>/`:

| Run | Generated Artifacts | What to Look For |
| --- | --- | --- |
| `eval-tutorial-detector-multiclass` | `detection_error_gallery_*.png`<br>`detection_error_analysis_*.json` | Class-specific FP/FN counts across all 7 categories (green = GT, red = predictions). |
| `eval-tutorial-detector-object-only` | `detection_error_gallery_*.png`<br>`detection_error_analysis_*.json` | Pure localization FP/FN counts (typically higher recall/mAP since class confusion is removed). |
| `eval-tutorial-classifier` | `gradcam_mobilenet_v3_small.png`<br>`pr_curves_mobilenet_v3_small.png`<br>`error_gallery_mobilenet_v3_small.png`<br>`error_analysis_mobilenet_v3_small.json` | Grad-CAM focus regions, per-class AP/F1, and highest-confidence misclassifications. |

Print a summary of all three JSON error reports in your terminal:

```bash
python - <<'EOF'
import glob, json

for pattern in (
    "output/eval-tutorial-detector-multiclass/*/detection_error_analysis_*.json",
    "output/eval-tutorial-detector-object-only/*/detection_error_analysis_*.json",
    "output/eval-tutorial-classifier/*/error_analysis_*.json",
):
    matches = sorted(glob.glob(pattern))
    if not matches:
        continue
    path = matches[-1]
    data = json.load(open(path, encoding="utf-8"))
    print(f"\n=== {path} ===")
    if "macro_f1" in data:
        print(f"Samples: {data['num_samples']} | Errors: {data['num_errors']} ({data['error_rate']*100:.1f}%) | Macro-F1: {data['macro_f1']}")
        for entry in data["per_class_metrics"]:
            print(f"  Class {entry['class_id']}: P={entry['precision']:.2f} R={entry['recall']:.2f} F1={entry['f1']:.2f} AP={entry['average_precision']} (n={entry['support']})")
    else:
        print(f"Samples: {data['num_samples']} | Total FP: {data['total_false_positives']} | Total FN: {data['total_false_negatives']}")
EOF
```

---

## TensorBoard Visualization

Because all 6 runs (3 trainings + 3 evaluations) logged into `./output`, a single TensorBoard command displays everything side by side:

```bash
tensorboard --logdir ./output --port 6006
```

Open **`http://localhost:6006`** in your browser and inspect:

- **SCALARS tab:**
  - Compare `train-tutorial-detector-multiclass` vs. `train-tutorial-detector-object-only` (`val/map`, `val/precision`, `val/recall`, `train/loss`).
  - Inspect `train-tutorial-classifier` (`train/loss`, `val/loss`, `val/accuracy`, `val/f1`, and `lr-AdamW`).
- **IMAGES tab:**
  - **Confusion matrix & per-class ROC curves** from classification evaluation.
  - **`Explainability/GradCAM (mobilenet_v3_small)`** — heatmap overlays showing which pixels drove each prediction.
  - **`ErrorAnalysis/PR_Curves` & `ErrorAnalysis/Gallery`** — per-class Precision-Recall plots and top misclassified samples.
  - **`ErrorAnalysis/DetectionGallery`** — ground-truth vs. predicted bounding boxes on the hardest validation frames.

Next: **[Step 4: Real-Time Deployment & Export](4-deployment-and-export.md)**.
