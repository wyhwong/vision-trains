# TensorBoard & Profiling

Every training and evaluation run logs structured metrics, learning rates, and visual figures to TensorBoard, and you can profile any pipeline run with `pyinstrument` to locate bottlenecks.

---

## TensorBoard Visualization

All training and evaluation runs write TensorBoard event logs under `<output_dir>`:

```bash
tensorboard --logdir ./output --port 6006
```

Open **`http://localhost:6006`** to inspect:

- **Classification:** `train_loss`, `val_loss`, `val_accuracy`, `val_f1`, learning rate / momentum / weight decay schedules, per-class **ROC curves**, **Confusion Matrices**, sample image grids, **Grad-CAM** heatmaps, and error galleries.
- **Object Detection:** `train_loss` (plus per-component RPN/box/classifier losses), `val_loss`, `val_map` (`mAP@0.50:0.95`), `val_map_50`, `val_map_75`, per-class **Precision-Recall curves**, GT-vs-prediction sample overlays, and FP/FN detection error galleries.

### ROC & Metric Curves
![ROC curve in TensorBoard](../preview-tensorboard-1.png)

### Sample Images & Hyperparameters
![Sample images and parameters in TensorBoard](../preview-tensorboard-2.png)

---

## Performance Profiling (`vision-trains profile`)

Requires the `dev` dependency `pyinstrument`:

```bash
vision-trains profile \
  --config-path config.yml \
  --output-dir ./output \
  --interval 0.001 \
  --timeline
```

Generates an interactive `<output_dir>/profile.html` call-tree report and prints a colored terminal summary so you can pinpoint data loading, preprocessing, or model bottlenecks:

![Pyinstrument profile report](../preview-profile-report.png)
