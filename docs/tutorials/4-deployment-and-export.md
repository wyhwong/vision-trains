# Step 4: Real-Time Deployment & Export

Now play with **all four** real-time deployment patterns using your trained checkpoints, then optionally export a checkpoint to ONNX. For a deep dive into how inference works internally in each mode, see the [Deployment Guides](../guides/deployment/index.md).

---

## Deployment Configurations (All 4 Modes)

Save the four deployment YAML files under `configs/`:

=== "1. Detector (Class Mapping)"

    Detects objects and displays the **detector's own class label** (`bottle`, `cup`, `chair`, `bed`, `laptop`, `cell phone`, `book`):

    ```yaml title="configs/deploy_1_detector_multiclass.yml"
    source: 0
    device: auto
    score_threshold: 0.4
    host: 127.0.0.1
    port: 8000
    window_name: "1. Detector (Class Mapping)"

    detector:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 7
      weights: null
      checkpoint_path: <DET_MULTI_CKPT>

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

=== "2. Detector (Object-Only)"

    Detects objects class-agnostically (`num_classes: 1`) and displays **`object`** for every detected box:

    ```yaml title="configs/deploy_2_detector_object_only.yml"
    source: 0
    device: auto
    score_threshold: 0.4
    host: 127.0.0.1
    port: 8000
    window_name: "2. Detector (Object-Only)"

    detector:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 1
      weights: null
      checkpoint_path: <DET_OBJ_CKPT>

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

=== "3. Detector (Object-Only) + Classifier"

    Object-only detector localizes each box → **crops the detected object from the full image and resizes it** → classifier predicts the class and **overrides `"object"`** as the final label:

    ```yaml title="configs/deploy_3_object_detector_plus_classifier.yml"
    source: 0
    device: auto
    score_threshold: 0.4
    host: 127.0.0.1
    port: 8000
    window_name: "3. Object Detector + Classifier"

    detector:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 1
      weights: null
      checkpoint_path: <DET_OBJ_CKPT>

    classifier:
      backbone: mobilenet_v3_small
      num_classes: 7
      weights: null
      checkpoint_path: <CLS_CKPT>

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

=== "4. Classifier Only"

    No detector — classifies the **full image directly without cropping**:

    ```yaml title="configs/deploy_4_classifier_only.yml"
    source: 0
    device: auto
    host: 127.0.0.1
    port: 8000
    window_name: "4. Classifier Only (Full Image)"

    classifier:
      backbone: mobilenet_v3_small
      num_classes: 7
      weights: null
      checkpoint_path: <CLS_CKPT>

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

Fill in all checkpoint placeholders across `configs/deploy_*.yml` automatically:

```bash
python - <<'EOF'
import glob
from pathlib import Path

replacements = {
    "<DET_MULTI_CKPT>": sorted(glob.glob("output/train-tutorial-detector-multiclass/*/best.ckpt"))[-1],
    "<DET_OBJ_CKPT>": sorted(glob.glob("output/train-tutorial-detector-object-only/*/best.ckpt"))[-1],
    "<CLS_CKPT>": sorted(glob.glob("output/train-tutorial-classifier/*/best.ckpt"))[-1],
}
for yml_path in sorted(Path("configs").glob("deploy_*.yml")):
    text = yml_path.read_text(encoding="utf-8")
    for placeholder, ckpt in replacements.items():
        text = text.replace(placeholder, ckpt)
    yml_path.write_text(text, encoding="utf-8")
    print(f"Updated {yml_path}")
EOF
```

!!! tip "No webcam attached?"
    Every command below works without a camera! Simply replace `--source 0` with your downloaded validation images:
    - For configs 1, 2, 3: `--source ./data/detection/val/images --loop-media`
    - For config 4: `--source ./data/classification/val/cup --loop-media`

---

## Launch & Compare All 4 Modes

```bash
# 1. Detector with class mapping (native OpenCV window)
vision-trains deploy -c configs/deploy_1_detector_multiclass.yml --source 0

# 2. Detector with object-only mapping (every box labeled "object")
vision-trains deploy -c configs/deploy_2_detector_object_only.yml --source 0

# 3. Object-only detector + classifier (crops ROI & classifier overrides label!)
#    Stream live to browser at http://127.0.0.1:8000/ + expose FastAPI JSON endpoint
vision-trains deploy \
  -c configs/deploy_3_object_detector_plus_classifier.yml \
  --source 0 \
  --stream-to-browser \
  --with-fastapi-endpoint \
  --port 8000

# 4. Classifier only (full-image classification, no cropping)
vision-trains deploy -c configs/deploy_4_classifier_only.yml --source 0
```

While running Mode 3 with `--with-fastapi-endpoint`, query the live JSON snapshot in another terminal:

```bash
curl -s http://127.0.0.1:8000/api/v1/inference | python -m json.tool
```

Notice that each item's final `"label"` (and `"score"`) comes from the **classifier** (overriding `"det_label": "object"`), while `"det_label"` and `"cls_label"` remain available for traceability.

Run any config headlessly (no GUI window):

```bash
vision-trains deploy-headless \
  -c configs/deploy_3_object_detector_plus_classifier.yml \
  --source ./data/detection/val/images \
  --max-frames 5
```

---

## Bonus: Export to ONNX

Export any checkpoint to ONNX, `torch.export`, or dynamic INT8 in one command (see the [Model Export Guide](../guides/export.md)):

```bash
CLS_CKPT=$(ls -t output/train-tutorial-classifier/*/best.ckpt | head -n 1)
vision-trains export \
  -c configs/train_classifier.yml \
  --checkpoint "$CLS_CKPT" \
  --format onnx \
  -o ./output/tutorial_classifier.onnx
```

---

## Where to Go Next

- Explore the 4 deployment mode guides: [Detector Class-Mapped](../guides/deployment/detector-with-classes.md), [Detector Object-Only](../guides/deployment/detector-object-only.md), [Detector + Classifier](../guides/deployment/detector-and-classifier.md), and [Classifier Only](../guides/deployment/classifier-only.md).
- Register custom PyTorch models or OpenCV filters in the [Plugin Registry Guide](../guides/plugin-registry.md).
- Browse all programmatic APIs in the [Python API Reference](../reference/python-api.md).
