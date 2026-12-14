# Step 2: Training Models

We will train **three compact MobileNetV3 models** into `./output` so you can compare all four deployment modes in Step 4:

1. **Multi-class Detector** (`num_classes: 7`, `ignore_dataset_mapping: false`) — predicts bounding boxes and class labels directly.
2. **Object-Only Detector** (`num_classes: 1`, `ignore_dataset_mapping: true` → `{"object": 0}`) — ignores COCO categories to train a pure object localizer.
3. **Image Classifier** (`num_classes: 7`) — uses `WeightedRandomSampler`, Focal Loss, automatic `class_weights: auto`, label smoothing, and MixUp.

!!! note "Hardware acceleration"
    All configs set `device: auto` (CUDA GPU or Apple Silicon MPS if available, falling back to CPU). If you hit any MPS operator limitation on macOS, switch `device: cpu` — these compact models still finish in 1–3 minutes on CPU.

---

## Training Configurations

Save all three YAML files under `configs/`:

=== "1. Detector (Class Mapping)"

    ```yaml title="configs/train_detector_multiclass.yml"
    task: detection
    enable_training: true
    enable_evaluation: false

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
      spatial_config:
        hflip_prob: 0.5
        vflip_prob: 0.0

    model:
      backbone: fasterrcnn_mobilenet_v3_large_320_fpn
      num_classes: 7
      weights: DEFAULT

    training:
      name: tutorial-detector-multiclass
      num_epochs: 3
      device: auto
      precision: 32
      criterion: map
      score_threshold: 0.4
      iou_threshold: 0.5
      trainset_dir: ./data/detection/train
      valset_dir: ./data/detection/val
      validate_every: 1
      save_every: 3
      patience: 3
      random_seed: 42
      optimizer:
        name: adamw
        lr: 0.0003
        weight_decay: 0.0001
      scheduler:
        name: cosine
        lr_min: 0.00001
    ```

=== "2. Detector (Object-Only)"

    ```yaml title="configs/train_detector_object_only.yml"
    task: detection
    enable_training: true
    enable_evaluation: false

    dataloader:
      batch_size: 4
      num_workers: 0
      ignore_dataset_mapping: true   # collapses all 7 COCO classes -> {"object": 0}

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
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
      num_classes: 1                 # required to be 1 when ignore_dataset_mapping: true
      weights: DEFAULT

    training:
      name: tutorial-detector-object-only
      num_epochs: 3
      device: auto
      precision: 32
      criterion: map
      score_threshold: 0.4
      iou_threshold: 0.5
      trainset_dir: ./data/detection/train
      valset_dir: ./data/detection/val
      validate_every: 1
      save_every: 3
      patience: 3
      random_seed: 42
      optimizer:
        name: adamw
        lr: 0.0003
        weight_decay: 0.0001
      scheduler:
        name: cosine
        lr_min: 0.00001
    ```

=== "3. Classifier"

    ```yaml title="configs/train_classifier.yml"
    task: classification
    enable_training: true
    enable_evaluation: false

    dataloader:
      batch_size: 16
      num_workers: 0
      use_weighted_sampler: true

    preprocessing:
      mean: [0.485, 0.456, 0.406]
      std: [0.229, 0.224, 0.225]
      resize_config:
        width: 128
        height: 128
        interpolation: bilinear
      spatial_config:
        hflip_prob: 0.5
        vflip_prob: 0.0
        max_rotate_in_degree: 10.0
      color_config:
        allow_gray_scale: false
        allow_random_color: true

    model:
      backbone: mobilenet_v3_small
      num_classes: 7
      weights: DEFAULT

    training:
      name: tutorial-classifier
      num_epochs: 5
      device: auto
      precision: 32
      criterion: f1
      loss_type: focal
      focal_gamma: 2.0
      class_weights: auto
      label_smoothing: 0.05
      mixup_alpha: 0.2
      trainset_dir: ./data/classification/train
      valset_dir: ./data/classification/val
      validate_every: 1
      save_every: 5
      patience: 5
      random_seed: 42
      optimizer:
        name: adamw
        lr: 0.001
        weight_decay: 0.0001
      scheduler:
        name: cosine
        lr_min: 0.00001
    ```

---

## Run All Three Trainings

```bash
vision-trains run -c configs/train_detector_multiclass.yml  -o ./output
vision-trains run -c configs/train_detector_object_only.yml -o ./output
vision-trains run -c configs/train_classifier.yml           -o ./output
```

Each run writes its best checkpoint (`best.ckpt`), final checkpoint (`last.ckpt`), `training.yml`, and TensorBoard event logs under `./output/train-<name>/<UTC_TIMESTAMP>/`:

```text
output/
├── train-tutorial-detector-multiclass/<timestamp>/best.ckpt
├── train-tutorial-detector-object-only/<timestamp>/best.ckpt
└── train-tutorial-classifier/<timestamp>/best.ckpt
```

Next: **[Step 3: Evaluation, Error Analysis & TensorBoard](3-evaluation-and-monitoring.md)**.
