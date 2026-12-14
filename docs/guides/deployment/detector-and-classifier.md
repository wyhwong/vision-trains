# Detector + Classifier (Two-Stage)

When **both `detector` and `classifier`** (with their respective `detector_preprocessing` and `classifier_preprocessing`) are configured, `vision-trains` runs in **`two_stage`** mode:

- **Stage 1 (`detector`)** finds bounding boxes in the full image.
- **Stage 2 (`classifier`)** crops each detected object from the full image, resizes it to the classifier's input dimensions, classifies every crop in a single batch, and **overrides the detector's label as the final class label**.

---

## What Happens During Inference

```mermaid
flowchart LR
    F["Full Input Frame\n(RGB)"] --> DPRE["detector_preprocessing"]
    DPRE --> DET["Stage 1: DetectorModel\n(Class-Mapped OR Object-Only)"]
    DET --> BOX["Rescale Detected Boxes\nto Original Frame Pixels"]
    BOX --> CROP["Crop Each Detected ROI\nframe[y1:y2, x1:x2]"]
    F --> CROP
    CROP --> CPRE["classifier_preprocessing\n(Resize & Normalize Each Crop)"]
    CPRE --> CLS["Stage 2: ClassifierModel\n(Single Batched Forward + Softmax)"]
    CLS --> OVR["Final Label Override:\nlabel = cls_label (overrides det_label)\nscore = cls_score"]
    OVR --> TRK["LightweightObjectTracker\n#1 cup 0.89 (2.7s)"]
```

Step by step for every incoming frame:

1. **Stage 1 — Object Localization:** `DetectorModel` runs on the preprocessed frame, filters detections by `score_threshold`, and maps boxes back to original pixel coordinates `[x1, y1, x2, y2]`.
2. **ROI Cropping & Resizing:** For each surviving box, `InferencePipeline` slices the exact region `frame_rgb[y1:y2, x1:x2]` out of the full image and transforms it with `classifier_preprocessing` (resizing and normalizing every crop to `classifier_preprocessing.resize_config`).
3. **Stage 2 — Batched Classification:** All cropped tensors are stacked into a single batch `[N, 3, H, W]` and passed once through `ClassifierModel`, followed by `softmax` to get the top-1 `cls_class_id`, `cls_label`, and `cls_score`.
4. **Classifier Overrides Detector Label:** Because a classifier is provided:
   - The final **`label`** is **`cls_label`** (overriding `det_label`, such as `"object"` from an object-only detector).
   - The final **`score`** is **`cls_score`**.
   - On-frame overlays render `#<track_id> <cls_label> <cls_score> (<duration>s)` — clean and uncluttered, without duplicating the detector's label.
   - In FastAPI JSON responses, `det_label` / `det_score` and `cls_label` / `cls_score` are still preserved alongside `label` / `score` for full traceability.
5. **Empty Detections:** If Stage 1 detects 0 objects in a frame, Stage 2 is skipped completely (`results: []`).

---

## Recommended Pattern: Object-Only Detector + Specialist Classifier

Training the detector with `dataloader.ignore_dataset_mapping: true` (`num_classes: 1`) and pairing it with a dedicated classifier lets you:

- Keep a **single reusable object detector** even as your classification taxonomy evolves.
- Swap in a higher-resolution or fine-grained classifier (e.g., classifying SKU variants, species, defect types, or quality grades) without re-annotating bounding boxes or retraining the detector.

---

## Configuration Example

```yaml title="deploy_two_stage.yml"
source: 0
device: auto
score_threshold: 0.4

detector:
  backbone: fasterrcnn_mobilenet_v3_large_320_fpn
  num_classes: 1                          # object-only detector (or N for class-mapped)
  weights: null
  checkpoint_path: ./output/train-detector-object-only/best.ckpt

classifier:
  backbone: mobilenet_v3_small
  num_classes: 7
  weights: null
  checkpoint_path: ./output/train-classifier/best.ckpt

detector_preprocessing:
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  resize_config:
    width: 320
    height: 320
    interpolation: bilinear
    padding: center
    maintain_aspect_ratio: true

classifier_preprocessing:
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  resize_config:
    width: 128
    height: 128
    interpolation: bilinear

detector_labels:
  0: object

classifier_labels:
  0: bed
  1: book
  2: bottle
  3: cell_phone
  4: chair
  5: cup
  6: laptop
```

```bash
vision-trains deploy -c deploy_two_stage.yml --source 0 --stream-to-browser --with-fastapi-endpoint
```

---

## JSON Response Output (`GET /api/v1/inference`)

Notice `"label": "cup"` overrides `"det_label": "object"`:

```json
{
  "track_id": 1,
  "bbox": [112, 84, 240, 228],
  "label": "cup",
  "score": 0.8934,
  "det_class_id": 1,
  "det_label": "object",
  "det_score": 0.9420,
  "cls_class_id": 5,
  "cls_label": "cup",
  "cls_score": 0.8934,
  "duration_seconds": 2.741,
  "frames_seen": 44
}
```
