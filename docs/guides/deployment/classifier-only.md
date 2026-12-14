# Classifier Only (Full-Image)

When **`classifier`** (and `classifier_preprocessing`) is configured **without** a `detector`, `vision-trains` runs in single-stage **`classifier_only`** mode and classifies the **entire full image directly without cropping anything**.

---

## What Happens During Inference

```mermaid
flowchart LR
    F["Full Input Frame\n(BGR -> RGB, H x W)"] --> PRE["classifier_preprocessing\n(Resize & Normalize Full Frame — No Cropping)"]
    PRE --> CLS["ClassifierModel\n(Single Forward + Softmax)"]
    CLS --> ITEM["Full-Frame Prediction\nbbox = [0, 0, W, H]\nlabel = cls_label, score = cls_score"]
    ITEM --> TRK["LightweightObjectTracker\n(Tracks Duration of Active Class)"]
    TRK --> OUT["Top-Left Caption Overlay\n(No Outer Bounding Box)\n#1 cup 0.95 (5.1s)"]
```

1. **No Detection & No Cropping:** The detector stage is skipped entirely. The entire frame `(H, W)` is passed straight into `classifier_preprocessing` (resized and normalized to the classifier's configured dimensions).
2. **Full-Image Classification:** `ClassifierModel` computes class probabilities via `softmax` and selects the top-1 `cls_class_id`, `cls_label` (mapped via `classifier_labels`), and `cls_score`.
3. **Final Label & Metadata:**
   - `label` = `cls_label`, `score` = `cls_score`.
   - `det_class_id`, `det_label`, and `det_score` are `null`.
   - `bbox` spans the entire frame `[0, 0, orig_w, orig_h]`.
4. **Tracking & Clean Full-Frame Overlay:** `LightweightObjectTracker` tracks how long the current full-frame class persists (`duration_seconds` resets to a new `track_id` whenever the predicted class changes). On screen, the overlay renders a neat top-left caption `#<track_id> <cls_label> <cls_score> (<duration>s)` without drawing a box border around the edges of the video.

---

## Configuration Example

```yaml title="deploy_classifier_only.yml"
source: 0
device: auto

classifier:
  backbone: mobilenet_v3_small
  num_classes: 7
  weights: null
  checkpoint_path: ./output/train-classifier/best.ckpt

classifier_preprocessing:
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  resize_config:
    width: 128
    height: 128
    interpolation: bilinear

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
# Live OpenCV window
vision-trains deploy -c deploy_classifier_only.yml --source 0

# Or classify an image folder headlessly
vision-trains deploy-headless -c deploy_classifier_only.yml --source ./data/classification/val/cup --max-frames 5
```

---

## JSON Response Output (`GET /api/v1/inference`)

```json
{
  "track_id": 1,
  "bbox": [0, 0, 640, 480],
  "label": "cup",
  "score": 0.9512,
  "det_class_id": null,
  "det_label": null,
  "det_score": null,
  "cls_class_id": 5,
  "cls_label": "cup",
  "cls_score": 0.9512,
  "duration_seconds": 5.104,
  "frames_seen": 82
}
```

---

## When to Use This Mode

- **Scene classification, state monitoring, or pass/fail inspection** where the whole frame (or a fixed camera ROI) represents one class at a time.
- **Ultra-low-latency edge inference** when you do not need object localization.
- If multiple objects appear in the same frame and need individual bounding boxes, use [Detector Only (Class-Mapped)](detector-with-classes.md) or [Detector + Classifier (Two-Stage)](detector-and-classifier.md).
