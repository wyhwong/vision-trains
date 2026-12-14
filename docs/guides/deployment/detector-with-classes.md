# Detector Only (Class-Mapped)

When **`detector`** (and `detector_preprocessing`) is configured **without** a `classifier`, `vision-trains` runs in single-stage **`detector_only`** mode using the detector's own learned class mapping.

---

## What Happens During Inference

```mermaid
flowchart LR
    F["Input Frame\n(BGR -> RGB)"] --> PRE["detector_preprocessing\n(Resize / Aspect-Ratio Pad)"]
    PRE --> DET["DetectorModel\n(num_classes = N)"]
    DET --> FILT["Filter by score_threshold\n& Rescale Boxes to Original Pixels"]
    FILT --> LBL["Resolve Label from detector_labels\nFinal label = det_label\nFinal score = det_score"]
    LBL --> TRK["LightweightObjectTracker\n(track_id + duration_seconds)"]
    TRK --> OUT["Draw Box + Caption:\n#1 cup 0.92 (3.4s)\n& Serve JSON"]
```

1. **Detection & Box Rescaling:** The detector runs on the preprocessed frame, discards boxes below `score_threshold`, and maps surviving bounding boxes back to the original image pixel coordinates `[x1, y1, x2, y2]` (undoing any aspect-ratio padding).
2. **Label Resolution:** Because no classifier is configured, each box's final **`label`** and **`score`** come directly from the detector (`det_label` / `det_score`), mapped through `detector_labels` (1-indexed: `1..N`, where `0` is TorchVision background).
3. **No Cropping or Stage-2 Pass:** `cls_class_id`, `cls_label`, and `cls_score` are `null`.
4. **Tracking & Rendering:** `LightweightObjectTracker` tracks objects per detector class across frames, drawing each bounding box and caption `#<track_id> <det_label> <det_score> (<duration>s)`.

---

## Configuration Example

```yaml title="deploy_detector_multiclass.yml"
source: 0
device: auto
score_threshold: 0.4

detector:
  backbone: fasterrcnn_mobilenet_v3_large_320_fpn
  num_classes: 7
  weights: null
  checkpoint_path: ./output/train-detector-multiclass/best.ckpt

detector_preprocessing:
  mean: [0.485, 0.456, 0.406]
  std: [0.229, 0.224, 0.225]
  resize_config:
    width: 320
    height: 320
    interpolation: bilinear
    padding: center
    maintain_aspect_ratio: true

detector_labels:
  1: bottle
  2: cup
  3: chair
  4: bed
  5: laptop
  6: cell phone
  7: book
```

```bash
vision-trains deploy -c deploy_detector_multiclass.yml --source 0
```

---

## JSON Response Output (`GET /api/v1/inference`)

```json
{
  "track_id": 1,
  "bbox": [112, 84, 240, 228],
  "label": "cup",
  "score": 0.9214,
  "det_class_id": 2,
  "det_label": "cup",
  "det_score": 0.9214,
  "cls_class_id": null,
  "cls_label": null,
  "cls_score": null,
  "duration_seconds": 3.412,
  "frames_seen": 52
}
```

---

## When to Use This Mode

- You want **lowest latency** for multi-object localization + classification in a single forward pass.
- Your target classes are well-separated visually and do not need a dedicated fine-grained Stage-2 classifier.
- To separate localization from fine-grained classification, see [Detector Only (Object-Only)](detector-object-only.md) and [Detector + Classifier (Two-Stage)](detector-and-classifier.md).
