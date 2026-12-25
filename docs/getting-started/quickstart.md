# Quick Start

Every experiment in `vision-trains` follows four simple steps (for a complete 4-part hands-on walkthrough with a real ~35 MB dataset covering training, error analysis, TensorBoard, and all 4 deployment modes, see the [End-to-End Tutorial](../tutorials/index.md)):

1. Prepare your dataset (`ImageFolder` or COCO JSON) and export a starter preset if desired.
2. Inspect dataset normalization statistics and class mappings via CLI.
3. Run training and/or evaluation with a single YAML configuration file (see the [Visual Pipeline Configuration Guide](../guides/pipeline-configuration.md) for diagrams of every field).
4. Export your checkpoint or deploy live with OpenCV, `--stream-to-browser`, or headless FastAPI endpoints.

---

## Step 1: Export a Quick-Start Preset (Optional)

Browse and export any built-in preset config for classification, object detection, or real-time deployment:

```bash
# List all available presets
python -m vision_trains preset list

# Export a starter YAML configuration
python -m vision_trains preset export --name detection_fast_mobilenet --output-path pipeline.yml
```

## Step 2: Compute Dataset Statistics

Both classification and detection datasets are supported automatically by the dataset helper commands:

```bash
# Compute per-channel RGB mean and standard deviation
python -m vision_trains compute-mean-and-std --dir-path ./path/to/train_dataset

# Inspect the class-to-index label mapping
python -m vision_trains get-output-mapping --dir-path ./path/to/train_dataset
```

---

## Step 3: Create a Pipeline YAML

=== "Image Classification"

    ```yaml
    task: classification
    enable_training: true
    enable_evaluation: true

    dataloader:
      batch_size: 8
      num_workers: 4

    preprocessing:
      mean: [0.4749, 0.4633, 0.4371]
      std: [0.2197, 0.2221, 0.2216]
      resize_config:
        width: 224
        height: 224
      spatial_config:
        hflip_prob: 0.5
        vflip_prob: 0.0
        max_rotate_in_degree: 10

    model:
      backbone: resnet18
      num_classes: 2
      weights: DEFAULT

    training:
      name: cats-vs-dogs
      num_epochs: 10
      device: auto
      precision: 32
      criterion: loss
      trainset_dir: ./dataset/train
      valset_dir: ./dataset/val
      optimizer:
        name: adamw
        lr: 1e-4
        weight_decay: 1e-4
      scheduler:
        name: cosine
        lr_min: 1e-6

    evaluation:
      name: cats-vs-dogs
      evalset_dir: ./dataset/eval
      device: auto
      precision: 32
      models:
        - backbone: resnet18
          num_classes: 2
          weights: DEFAULT
    ```

=== "Imbalanced Classification"

    ```yaml
    task: classification
    enable_training: true
    enable_evaluation: true

    dataloader:
      batch_size: 16
      num_workers: 4
      use_weighted_sampler: true

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      resize_config:
        width: 224
        height: 224
        interpolation: bilinear

    model:
      backbone: mobilenet_v3_small
      num_classes: 4
      weights: DEFAULT

    training:
      name: imbalanced-classifier
      num_epochs: 15
      device: auto
      criterion: f1
      loss_type: focal
      focal_gamma: 2.0
      class_weights: auto
      mixup_alpha: 0.2
      trainset_dir: ./dataset/train
      valset_dir: ./dataset/val
      optimizer:
        name: adamw
        lr: 1e-3
        weight_decay: 1e-4
      scheduler:
        name: cosine
        lr_min: 1e-5

    evaluation:
      name: imbalanced-classifier
      evalset_dir: ./dataset/val
      device: auto
      enable_explainability: true
      enable_error_analysis: true
      models:
        - backbone: mobilenet_v3_small
          num_classes: 4
          weights: DEFAULT
    ```

=== "Object Detection"

    ```yaml
    task: detection
    enable_training: true
    enable_evaluation: true

    dataloader:
      batch_size: 4
      num_workers: 4

    preprocessing:
      mean: [0.7317, 0.7345, 0.7196]
      std: [0.2085, 0.2161, 0.2241]
      resize_config:
        width: 320
        height: 320
        interpolation: bilinear
        padding: center
        maintain_aspect_ratio: true
      spatial_config:
        hflip_prob: 0.5
        vflip_prob: 0.0

    model:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 2
      weights: DEFAULT

    training:
      name: pet-detector
      num_epochs: 10
      device: auto
      precision: 32
      criterion: map
      trainset_dir: ./detection_dataset/train
      valset_dir: ./detection_dataset/val
      optimizer:
        name: adamw
        lr: 1e-4
        weight_decay: 1e-4
      scheduler:
        name: step
        step_size: 5
        gamma: 0.1

    evaluation:
      name: pet-detector
      evalset_dir: ./detection_dataset/eval
      device: auto
      precision: 32
      score_threshold: 0.5
      iou_threshold: 0.5
      models:
        - backbone: fasterrcnn_mobilenet_v3_large_320_fpn
          num_classes: 2
          weights: DEFAULT
    ```

---

## Step 4: Run, Monitor, Export & Deploy

```bash
# Run training / evaluation
vision-trains run -c pipeline.yml -o ./output

# Export a trained checkpoint to ONNX, torch.export (.pt2), or dynamic INT8
vision-trains export -c pipeline.yml --checkpoint ./output/best.ckpt --format onnx -o model.onnx

# Deploy live to a native OpenCV window or stream to a web browser
vision-trains deploy --preset deploy_realtime_fast --source 0
vision-trains deploy --preset deploy_realtime_fast --source 0 --stream-to-browser --port 8000
```

Launch TensorBoard to inspect curves, sample predictions, Grad-CAM heatmaps, and metrics:

```bash
tensorboard --logdir ./output
```
