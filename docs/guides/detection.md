# Object Detection

Set `task: detection` in your YAML configuration (or pass `task=TaskType.DETECTION` in Python) to train and evaluate TorchVision object detection models using the same declarative workflow as classification.

---

## Dataset Format (COCO JSON)

Object detection datasets use the standard COCO JSON format with a pure-Python loader (no `pycocotools` C compilation required):

```text
detection_dataset/
├── train/
│   ├── annotations.json
│   └── images/
│       ├── sample_01.jpg
│       ├── sample_02.jpg
│       └── ...
├── val/
│   ├── annotations.json
│   └── images/
│       └── ...
└── eval/
    ├── annotations.json
    └── images/
        └── ...
```

Each `annotations.json` contains standard `images`, `annotations` (with `[x, y, width, height]` bounding boxes), and `categories` sections:

```json
{
  "images": [
    {"id": 1, "file_name": "sample_01.jpg", "width": 128, "height": 128}
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [12, 16, 48, 48],
      "area": 2304.0,
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 1, "name": "cat"},
    {"id": 2, "name": "dog"}
  ]
}
```

!!! info "Background Class Convention"
    TorchVision detection architectures reserve class index `0` for `__background__`.

    - Set `model.num_classes` to the number of **foreground object classes** (e.g., `2` for `cat` and `dog`).
    - `CocoDetectionDataset` automatically maps categories deterministically to `1..N` (e.g., `{"cat": 1, "dog": 2}`), and `initialize_detector` configures `num_classes + 1` output heads internally.

---

## Supported Detection Backbones

All 9 TorchVision detection architectures automatically have their classification / box prediction heads replaced for `num_classes + 1`:

| Family | Supported `backbone` Values | Notes |
| --- | --- | --- |
| **Faster R-CNN** | `fasterrcnn_resnet50_fpn`, `fasterrcnn_resnet50_fpn_v2`, `fasterrcnn_mobilenet_v3_large_fpn`, `fasterrcnn_mobilenet_v3_large_320_fpn` | Two-stage anchor-based detectors; MobileNetV3-320 is fast on CPU & edge devices |
| **RetinaNet** | `retinanet_resnet50_fpn`, `retinanet_resnet50_fpn_v2` | Single-stage focal-loss detectors |
| **FCOS** | `fcos_resnet50_fpn` | Anchor-free single-stage detector |
| **SSD / SSDLite** | `ssd300_vgg16`, `ssdlite320_mobilenet_v3_large` | Lightweight single-shot detectors |

---

## Bounding-Box-Aware Preprocessing

When `task: detection` is active, `Preprocessor` constructs a `torchvision.transforms.v2` pipeline over `(tv_tensors.Image, target_dict)`:

- **Spatial Augmentations** (`RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation`, `CenterCrop`, `RandomCrop`) automatically transform both image pixels and bounding-box coordinates.
- **Resize & Aspect-Ratio Padding** (`ResizeAndPadding`) scales and shifts bounding boxes to stay aligned with padded images.
- **Box Sanitization** (`v2.SanitizeBoundingBoxes`) drops degenerate boxes that move outside the canvas after cropping or rotation.
- **Normalization:** `preprocessing.mean` and `preprocessing.std` are passed directly to each detector's internal `transform.image_mean` / `transform.image_std` (preventing double normalization).

---

## Metrics & TensorBoard Diagnostics

During validation and evaluation, `DetectorModel` computes full COCO-style metrics without external compiled dependencies:

- **Validation Criteria:** Choose `criterion: loss` (minimize total detection loss) or `criterion: map` (maximize `val_map`, i.e., `mAP@0.50:0.95`) for `ModelCheckpoint` and `EarlyStopping`.
- **Logged Scalars:**
  - Training: `train_loss` plus every detector component loss (e.g. `train_loss_classifier`, `train_loss_box_reg`, `train_loss_objectness`, `train_loss_rpn_box_reg`).
  - Validation: `val_loss`, `val_map`, `val_map_50`, `val_map_75`.
  - Evaluation: `test_map`, `test_map_50`, `test_map_75`, `test_precision`, `test_recall`.
- **Logged Visuals:**
  - Sample detection grids overlaying **ground-truth boxes (green)** and **predicted boxes (red, filtered by `score_threshold`)**.
  - Per-class **Precision-Recall curves** with AP annotations at `iou_threshold`.
- **Error Analysis (`evaluation.enable_error_analysis: true`):**
  - Matches predictions against ground truth at `iou_threshold` / `score_threshold` to compute per-frame false positives (FP) and false negatives (FN).
  - Saves `detection_error_analysis_<backbone>.json` and a visual gallery (`detection_error_gallery_<backbone>.png`) of the highest-error frames (and logs it to TensorBoard).
- **Object-Only / Class-Agnostic Detection (`dataloader.ignore_dataset_mapping: true`):**
  - Set `dataloader.ignore_dataset_mapping: true` and `model.num_classes: 1` in your pipeline YAML to ignore all COCO category labels and train a pure object localizer with mapping `{"object": 0}` (internally mapped to TorchVision foreground ID `1`, with `0` reserved for background).
  - Ideal as Stage 1 of a two-stage detector + classifier deployment — see [Detector Only (Object-Only)](deployment/detector-object-only.md) and [Detector + Classifier (Two-Stage)](deployment/detector-and-classifier.md).
- **Custom Detectors:** You can register your own TorchVision-compatible detection model via `@vision_trains.register_detector("my_detector")` (or `@vision_trains.register_backbone("my_detector", task="detection")`) — see [Plugin Registry](plugin-registry.md).
