# Detector Only (Object-Only)

When a detector is trained with **`dataloader.ignore_dataset_mapping: true`** (and `model.num_classes: 1`), `vision-trains` ignores all category labels in your COCO `annotations.json` and trains a **class-agnostic object detector** with mapping `{"object": 0}`.

Deploying that model alone runs in **`detector_only`** mode where every detected foreground box is labeled `"object"`.

---

## How Training & Inference Work Together

```mermaid
flowchart LR
    subgraph Train["Training / Evaluation YAML"]
        COCO["Multi-Class COCO Dataset\n(cup, bottle, book, ...)"] --> IGN["dataloader.ignore_dataset_mapping: true\nMapping -> {'object': 0}\nmodel.num_classes: 1"]
        IGN --> CKPT["Object-Only Detector\nbest.ckpt"]
    end

    subgraph Deploy["Real-Time Deployment (Detector Only)"]
        F["Input Frame"] --> DET["Object-Only Detector"]
        DET --> LBL["detector_labels: {0: 'object'}\nFinal label = 'object'\nFinal score = det_score"]
        LBL --> TRK["LightweightObjectTracker\n#1 object 0.91 (4.2s)"]
    end

    CKPT --> DET
```

1. **During Training & Evaluation:** Setting `dataloader.ignore_dataset_mapping: true` in your YAML collapses every valid COCO annotation into a single foreground class (`{"object": 0}`, mapped internally to TorchVision foreground ID `1` with `0` reserved for background). Pydantic automatically enforces `task: detection` and `num_classes: 1`.
2. **During Deployment:** Every detected bounding box above `score_threshold` is rescaled to original frame pixels and labeled **`"object"`** — whether you specify `detector_labels: {0: "object"}`, `detector_labels: {1: "object"}`, or omit `detector_labels` altogether (single-class detectors default to `"object"`).
3. **No Cropping or Classifier Pass:** `cls_class_id`, `cls_label`, and `cls_score` remain `null`, and the overlay displays `#<track_id> object <det_score> (<duration>s)`.

---

## Configuration Examples

=== "Training YAML"

    ```yaml title="train_detector_object_only.yml"
    task: detection
    enable_training: true
    enable_evaluation: false

    dataloader:
      batch_size: 4
      num_workers: 0
      ignore_dataset_mapping: true   # collapses all COCO classes -> {"object": 0}

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      resize_config:
        width: 320
        height: 320
        interpolation: bilinear
        padding: center
        maintain_aspect_ratio: true

    model:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 1
      weights: DEFAULT

    training:
      name: object-only-detector
      num_epochs: 5
      device: auto
      criterion: map
      trainset_dir: ./data/detection/train
      valset_dir: ./data/detection/val
      optimizer: { name: adamw, lr: 0.0003, weight_decay: 0.0001 }
      scheduler: { name: cosine, lr_min: 0.00001 }
    ```

=== "Deployment YAML"

    ```yaml title="deploy_detector_object_only.yml"
    source: 0
    device: auto
    score_threshold: 0.4

    detector:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 1
      weights: null
      checkpoint_path: ./output/train-object-only-detector/best.ckpt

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
      0: object
    ```

```bash
vision-trains deploy -c deploy_detector_object_only.yml --source 0
```

---

## JSON Response Output (`GET /api/v1/inference`)

```json
{
  "track_id": 1,
  "bbox": [112, 84, 240, 228],
  "label": "object",
  "score": 0.9420,
  "det_class_id": 1,
  "det_label": "object",
  "det_score": 0.9420,
  "cls_class_id": null,
  "cls_label": null,
  "cls_score": null,
  "duration_seconds": 4.210,
  "frames_seen": 68
}
```

---

## When to Use This Mode

- **Generic object counting, presence detection, or dwell-time tracking** where you only care *where* objects are and *how long* they stay in view (`duration_seconds`).
- As **Stage 1** of a modular two-stage pipeline: train one reusable object-only localizer, then pair it with any specialist classifier in [Detector + Classifier (Two-Stage)](detector-and-classifier.md).
