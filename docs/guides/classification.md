# Image Classification

Image classification is the default task (`task: classification`). If `task` is omitted in a pipeline YAML, `vision-trains` automatically runs in classification mode for full backward compatibility.

---

## Dataset Format

Classification datasets follow standard TorchVision `ImageFolder` directory layouts, where each subdirectory represents a class name:

```text
dataset/
├── train/
│   ├── cats/
│   │   ├── cat_1.jpg
│   │   └── ...
│   └── dogs/
│       ├── dog_1.jpg
│       └── ...
├── val/
│   ├── cats/
│   └── dogs/
└── eval/
    ├── cats/
    └── dogs/
```

Classes are sorted alphabetically and indexed starting at `0` (e.g., `{"cats": 0, "dogs": 1}`).

---

## Choosing a Loss & Imbalance Strategy

```mermaid
flowchart TD
    Q1{"Severe class imbalance?"}
    Q1 -->|No| A1["loss_type: cross_entropy\nlabel_smoothing: 0.05\ncriterion: loss or accuracy"]
    Q1 -->|Yes| A2["loss_type: focal (focal_gamma: 2.0)\nclass_weights: auto\nuse_weighted_sampler: true\nmixup_alpha: 0.2\ncriterion: f1"]
```

---

## Supported Classification Backbones

All **80** TorchVision 0.29 classification models automatically have their final classification head adapted to `model.num_classes`:

| Family | Supported `backbone` Values |
| --- | --- |
| **ResNet / ResNeXt / Wide ResNet** | `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`, `resnext50_32x4d`, `resnext101_32x8d`, `resnext101_64x4d`, `wide_resnet50_2`, `wide_resnet101_2` |
| **ConvNeXt** | `convnext_tiny`, `convnext_small`, `convnext_base`, `convnext_large` |
| **EfficientNet & EfficientNetV2** | `efficientnet_b0`–`efficientnet_b7`, `efficientnet_v2_s`, `efficientnet_v2_m`, `efficientnet_v2_l` |
| **MobileNet & MNASNet & ShuffleNetV2** | `mobilenet_v2`, `mobilenet_v3_small`, `mobilenet_v3_large`, `mnasnet0_5`, `mnasnet0_75`, `mnasnet1_0`, `mnasnet1_3`, `shufflenet_v2_x0_5`, `shufflenet_v2_x1_0`, `shufflenet_v2_x1_5`, `shufflenet_v2_x2_0` |
| **Vision Transformer (ViT)** | `vit_b_16`, `vit_b_32`, `vit_l_16`, `vit_l_32`, `vit_h_14` |
| **Swin / SwinV2 / MaxViT** | `swin_t`, `swin_s`, `swin_b`, `swin_v2_t`, `swin_v2_s`, `swin_v2_b`, `maxvit_t` |
| **RegNet X & Y** | `regnet_x_400mf`, `regnet_x_800mf`, `regnet_x_1_6gf`, `regnet_x_3_2gf`, `regnet_x_8gf`, `regnet_x_16gf`, `regnet_x_32gf`, `regnet_y_400mf`, `regnet_y_800mf`, `regnet_y_1_6gf`, `regnet_y_3_2gf`, `regnet_y_8gf`, `regnet_y_16gf`, `regnet_y_32gf`, `regnet_y_128gf` |
| **AlexNet & VGG** | `alexnet`, `vgg11`, `vgg11_bn`, `vgg13`, `vgg13_bn`, `vgg16`, `vgg16_bn`, `vgg19`, `vgg19_bn` |
| **SqueezeNet & DenseNet** | `squeezenet1_0`, `squeezenet1_1`, `densenet121`, `densenet161`, `densenet169`, `densenet201` |
| **Inception & GoogLeNet** | `inception_v3`, `googlenet` |

---

## Training & Checkpointing

- **Loss Functions (`training.loss_type`):** `cross_entropy` (default) or `focal` (with `focal_gamma`)
- **Imbalanced Data & Regularization:**
  - `dataloader.use_weighted_sampler: true` — inverse-frequency `WeightedRandomSampler`
  - `training.class_weights: "auto"` (or explicit float list)
  - `training.label_smoothing`, `training.mixup_alpha`, `training.cutmix_alpha`
- **Custom Backbones:** Register custom PyTorch models with `@vision_trains.register_backbone("my_model", task="classification")` (or `@vision_trains.register_classifier("my_model")`) and reference `backbone: my_model` in YAML — see [Plugin Registry](plugin-registry.md).
- **Best-Model Criteria:** `loss` (minimize `val_loss`), `accuracy` (maximize `val_accuracy`), or `f1` (maximize `val_f1`)
- **Saved Artifacts** (under `<output_dir>/train-<name>/<timestamp>/`):
  - `best.ckpt` — Best checkpoint by validation criterion
  - `last.ckpt` — Final epoch checkpoint
  - `<name>-epoch=XX.ckpt` — Periodic checkpoints every `save_every` epochs
  - `training.yml` — Serialized configuration snapshot
  - `hparams.yaml` and TensorBoard event files
  - Optional `best.onnx` / `last.onnx` when `export_best_as_onnx` / `export_last_as_onnx` is enabled

---

## Evaluation, Explainability & Error Analysis

During evaluation (`enable_evaluation: true`), `ClassifierModel` computes and logs:

- Test loss (`test_loss`), accuracy (`test_accuracy`), and macro F1 (`test_f1`)
- Per-class **ROC curves** with trapezoidal AUC logged as TensorBoard figures
- Full **Confusion Matrix** logged both to the console/log file and as a TensorBoard figure
- **Grad-CAM Explainability (`evaluation.enable_explainability: true`):** Automatically hooks the last `Conv2d` layer (or `gradcam_target_layer`) and saves `gradcam_<backbone>.png` + TensorBoard figure.
- **Error Analysis (`evaluation.enable_error_analysis: true`):** Generates per-class Precision-Recall curves (`pr_curves_<backbone>.png`), a visual gallery of highest-confidence misclassifications (`error_gallery_<backbone>.png`), and a structured JSON report (`error_analysis_<backbone>.json`).
- Supports comparing multiple model checkpoints side by side via `evaluation.models`
