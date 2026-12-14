# vision-trains

[![PyPI version](https://badge.fury.io/py/vision-trains.svg)](https://pypi.org/project/vision-trains)
[![Python version](https://img.shields.io/pypi/pyversions/vision-trains)](https://pypi.org/project/vision-trains/)
[![Downloads](https://img.shields.io/pepy/dt/vision-trains)](https://github.com/wyhwong/vision-trains)
[![license](https://img.shields.io/badge/license-MIT-orange.svg)](https://github.com/wyhwong/vision-trains/blob/main/LICENSE)
[![CI](https://github.com/wyhwong/vision-trains/actions/workflows/cicd_pipeline.yml/badge.svg)](https://github.com/wyhwong/vision-trains/actions/workflows/cicd_pipeline.yml)

## Install as a Package

```bash
# With uv (recommended)
uv add vision-trains

# Or with pip
pip3 install vision-trains
```

## Examples of Pipeline Configuration

### Classification
- [pipeline_config_only_train.yml](https://github.com/wyhwong/vision-trains/blob/main/src/tests/test_data/pipeline_config_only_train.yml)
- [pipeline_config_only_eval.yml](https://github.com/wyhwong/vision-trains/blob/main/src/tests/test_data/pipeline_config_only_eval.yml)
- [full_pipeline_config.yml](https://github.com/wyhwong/vision-trains/blob/main/src/tests/test_data/full_pipeline_config.yml)

### Object Detection
- [detection_pipeline_config_only_train.yml](https://github.com/wyhwong/vision-trains/blob/main/src/tests/test_data/detection_pipeline_config_only_train.yml)
- [detection_pipeline_config_only_eval.yml](https://github.com/wyhwong/vision-trains/blob/main/src/tests/test_data/detection_pipeline_config_only_eval.yml)
- [detection_full_pipeline_config.yml](https://github.com/wyhwong/vision-trains/blob/main/src/tests/test_data/detection_full_pipeline_config.yml)

## CLI Commands

```bash
# Run training or evaluation
python -m vision_trains run --config-path <path to yml config> --output-dir <output_dir>

# Run training or evaluation with profiling report
python -m vision_trains profile --config-path <path to yml config> --output-dir <output_dir>

# Compute mean and std of dataset (classification ImageFolder or COCO detection)
python -m vision_trains compute-mean-and-std --dir-path <path to dataset>

# Get output mapping of dataset (classification ImageFolder or COCO detection)
python -m vision_trains get-output-mapping --dir-path <path to dataset>

# Browse and export built-in quick-start presets
python -m vision_trains preset list
python -m vision_trains preset export --name classification_resnet18 --output-path config.yml

# Deploy real-time detection + classification with native OpenCV video window (requires [inference] extra)
python -m vision_trains deploy --config-path <path to inference yml> --source 0 [--port 8000 --with-fastapi-endpoint]

# Deploy real-time detection + classification headlessly (no GUI window)
python -m vision_trains deploy-headless --config-path <path to inference yml> --source 0 [--port 8000 --with-fastapi-endpoint]
```

## Expected Folder Structure for Datasets

### Classification (`task: classification`)
```text
Dataset Directory
├── train
│   ├── <class1>
│   │   ├── <image1>
│   │   └── ...
│   └── <class2>
│       ├── <image1>
│       └── ...
├── val
│   └── ...
└── eval
    └── ...
```

### Object Detection (`task: detection`, COCO JSON Format)
```text
Dataset Directory
├── train
│   ├── annotations.json
│   └── images
│       ├── <image1>.jpg
│       └── ...
├── val
│   ├── annotations.json
│   └── images
│       └── ...
└── eval
    ├── annotations.json
    └── images
        └── ...
```

> **Note:** For object detection, class `0` is automatically reserved for the background class. Set `num_classes` to the number of foreground object categories (e.g., `2` for `cat` and `dog`), which are deterministically mapped to labels `1..N`.

## Pipeline Parameter Table

#### Pipeline Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| task | Machine learning task | str | `classification` | `classification`, `detection` |
| enable_training | Enable training | bool | / | `True`, `False` |
| enable_evaluation | Enable evaluation | bool | / | `True`, `False` |

#### Model Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| backbone | Model architecture to use | str | / | **Classification:** `resnet18`, `resnet34`, `resnet50`, `resnet152`, `alexnet`, `vgg11`, `vgg11_bn`, `vgg13`, `vgg13_bn`, `vgg16`, `vgg16_bn`, `vgg19`, `vgg19_bn`, `squeezenet1_0`, `squeezenet1_1`, `densenet121`, `densenet161`, `densenet169`, `densenet201`, `inception_v3` <br> **Detection:** `fasterrcnn_resnet50_fpn`, `fasterrcnn_resnet50_fpn_v2`, `fasterrcnn_mobilenet_v3_large_fpn`, `fasterrcnn_mobilenet_v3_large_320_fpn`, `fcos_resnet50_fpn`, `retinanet_resnet50_fpn`, `retinanet_resnet50_fpn_v2`, `ssd300_vgg16`, `ssdlite320_mobilenet_v3_large` |
| num_classes | Number of classes (foreground classes for detection) | int | / | Any positive integer |
| weights | Pretrained weights (`null` for random init) | Optional[str] | `DEFAULT` | Check TorchVision documentation or `null` |
| checkpoint_path | Path to `.ckpt` checkpoint | Optional[str] | `None` | Self-defined path |

#### Dataloader Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| batch_size | Batch size | int | / | Any positive integer |
| num_workers | Number of workers | int | `0` | Any non-negative integer |

#### Resize Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| width | Width of resized image | int | / | Any positive integer |
| height | Height of resized image | int | / | Any positive integer |
| interpolation | Interpolation method | str | `bicubic` | `nearest`, `nearest_exact`, `bilinear`, `bicubic` |
| padding | Padding alignment | Optional[str] | `None` | `top_left`, `top_right`, `bottom_left`, `bottom_right`, `center` |
| maintain_aspect_ratio | Maintain aspect ratio | bool | `False` | `True`, `False` |

#### Spatial Transform Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| hflip_prob | Horizontal flip probability | float | / | `[0, 1]` |
| vflip_prob | Vertical flip probability | float | / | `[0, 1]` |
| max_rotate_in_degree | Maximum rotation in degree | float | `0.0` | `[0, 180]` |
| allow_center_crop | Allow center crop | bool | `False` | `True`, `False` |
| allow_random_crop | Allow random crop | bool | `False` | `True`, `False` |

#### Color Transform Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| allow_gray_scale | Allow gray scale | bool | / | `True`, `False` |
| allow_random_color | Allow random color | bool | / | `True`, `False` |

#### Preprocessing Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| mean | Per-channel mean of dataset | list[float] | / | List of floats |
| std | Per-channel standard deviation of dataset | list[float] | / | List of floats |

#### Optimizer Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| name | Optimizer to use | str | / | `sgd`, `adam`, `rmsprop`, `adamw` |
| lr | Learning rate | float | / | Any positive float |
| weight_decay | Weight decay | float | `0.0` | Any non-negative float |
| momentum | Momentum | Optional[float] | `None` | Any non-negative float |
| alpha | Alpha (RMSprop) | Optional[float] | `None` | Any non-negative float |
| betas | Betas (Adam / AdamW) | Optional[tuple[float, float]] | `None` | Tuple of non-negative floats |

#### Scheduler Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| name | Scheduler to use | str | / | `step`, `cosine` |
| lr_min | Minimum learning rate (Cosine) | Optional[float] | `None` | Any non-negative float |
| step_size | Step size (StepLR) | Optional[int] | `None` | Any positive integer |
| gamma | Gamma (StepLR) | Optional[float] | `None` | Any non-negative float |

#### Training Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| name | Name of the experiment | str | / | Any string |
| num_epochs | Number of epochs | int | / | Any positive integer |
| trainset_dir | Path to training dataset | str | / | Any valid directory |
| valset_dir | Path to validation dataset | str | / | Any valid directory |
| testset_dir | Path to testing dataset | Optional[str] | `None` | Any valid directory |
| device | Accelerator to use | str | `cuda` | `cpu`, `cuda`, `mps`, `auto`, etc. |
| max_num_hrs | Maximum number of hours to run | Optional[float] | `None` | Any non-negative float |
| criterion | Criterion for best model & early stopping | str | `loss` | `loss`, `accuracy` (classification), `map` (detection) |
| validate_every | Validate every n epochs | int | `1` | Any positive integer |
| save_every | Save model every n epochs | int | `3` | Any positive integer |
| patience | Patience for early stopping | int | `5` | Any positive integer |
| random_seed | Random seed | int | `42` | Any positive integer |
| precision | Floating-point precision | int | str | `32` | `64`, `32`, `16`, `"64-true"`, `"32-true"`, `"16-mixed"`, `"bf16-mixed"` |
| score_threshold | Confidence threshold for detection visualization | float | `0.5` | `[0, 1]` |
| iou_threshold | IoU threshold for detection AP & PR curves | float | `0.5` | `[0, 1]` |
| export_last_as_onnx | Export last model as ONNX | bool | `False` | `True`, `False` |
| export_best_as_onnx | Export best model as ONNX | bool | `False` | `True`, `False` |

#### Evaluation Parameters

| Parameter | Description | Type | Default | Choices |
| --- | --- | --- | --- | --- |
| name | Name of the experiment | str | / | Any string |
| evalset_dir | Path to evaluation dataset | str | / | Any valid directory |
| models | List of `ModelConfig` entries to evaluate | list[ModelConfig] | / | List of model configs |
| device | Accelerator to use | str | `cuda` | `cpu`, `cuda`, `mps`, `auto`, etc. |
| precision | Floating-point precision | int | str | `32` | `64`, `32`, `16`, `"64-true"`, `"32-true"`, `"16-mixed"`, `"bf16-mixed"` |
| random_seed | Random seed | int | `42` | Any positive integer |
| score_threshold | Confidence threshold for detection visualization | float | `0.5` | `[0, 1]` |
| iou_threshold | IoU threshold for detection AP & PR curves | float | `0.5` | `[0, 1]` |
