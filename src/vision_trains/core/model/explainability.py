"""Grad-CAM explainability and classification/detection error analysis utilities."""

import json
import math
import os
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_recall_fscore_support
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou

from vision_trains.data_structures.metrics import (
    ClassMetricsEntry,
    DetectionErrorEntry,
    DetectionErrorReport,
    ErrorAnalysisReport,
    ErrorSample,
    ExplainabilitySummary,
)
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def find_last_conv_layer(model: nn.Module) -> tuple[str | None, nn.Module | None]:
    """Return ``(name, module)`` of the last ``nn.Conv2d`` layer in ``model``."""

    last_name: str | None = None
    last_module: nn.Module | None = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            last_name = name
            last_module = module
    return last_name, last_module


def resolve_target_layer(model: nn.Module, layer_name: str | None = None) -> tuple[str | None, nn.Module | None]:
    """Resolve a dotted layer path or fall back to the last ``nn.Conv2d`` layer."""

    if layer_name is None:
        return find_last_conv_layer(model)

    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise ValueError(f"Grad-CAM target layer '{layer_name}' was not found in model.")
    return layer_name, modules[layer_name]


class GradCAM:
    """Lightweight Gradient-weighted Class Activation Mapping (Grad-CAM) for PyTorch classifiers."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self._model = model
        self._target_layer = target_layer
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list[Any] = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, _module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_in: Any, grad_out: tuple[torch.Tensor, ...]) -> None:
        if grad_out and grad_out[0] is not None:
            self._gradients = grad_out[0].detach()

    def close(self) -> None:
        """Remove registered forward/backward hooks."""

        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None) -> np.ndarray:
        """Generate a normalized ``[0, 1]`` 2D Grad-CAM heatmap matching ``input_tensor`` spatial size.

        Args:
            input_tensor (torch.Tensor): Single image tensor of shape ``(1, C, H, W)`` or ``(C, H, W)``.
            target_class (int | None): Class index to explain; defaults to top predicted logit.

        Returns:
            np.ndarray: 2D float32 heatmap of shape ``(H, W)`` with values in ``[0, 1]``.
        """

        inp = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
        height, width = int(inp.shape[-2]), int(inp.shape[-1])
        was_training = self._model.training
        self._model.eval()
        self._activations = None
        self._gradients = None

        try:
            with torch.inference_mode(False), torch.enable_grad():
                inp_req = inp.detach().clone().requires_grad_(True)
                logits = self._model(inp_req)
                if target_class is None:
                    target_class = int(logits.argmax(dim=1).item())
                score = logits[0, target_class]
                self._model.zero_grad(set_to_none=True)
                score.backward()
        finally:
            self._model.train(was_training)

        if self._activations is None or self._gradients is None or self._activations.ndim != 4:
            return np.zeros((height, width), dtype=np.float32)

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(height, width), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros((height, width), dtype=np.float32)
        return cam_np


def _tensor_to_rgb_uint8(img: torch.Tensor, denorm_fn: Callable | None = None) -> np.ndarray:
    """Convert a CHW image tensor to an HWC uint8 RGB array."""

    tensor = img.detach().cpu().float()
    if denorm_fn is not None:
        try:
            tensor = denorm_fn(tensor)
        except Exception:  # pylint: disable=broad-exception-caught
            pass
    arr = tensor.clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def overlay_cam_on_image(img_rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a ``[0, 1]`` Grad-CAM heatmap onto an HWC uint8 RGB image using the ``jet`` colormap."""

    colormap = plt.get_cmap("jet")
    heatmap = (colormap(np.clip(cam, 0.0, 1.0))[:, :, :3] * 255.0).astype(np.float32)
    base = img_rgb_uint8.astype(np.float32)
    blended = (1.0 - alpha) * base + alpha * heatmap
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


def save_gradcam_grid(
    model: nn.Module,
    images: list[torch.Tensor],
    y_true: np.ndarray,
    y_probs: np.ndarray,
    output_dir: str,
    backbone: str,
    target_layer_name: str | None = None,
    denorm_fn: Callable | None = None,
    device: torch.device | str = "cpu",
    tb_writer: Any = None,
    step: int = 0,
) -> ExplainabilitySummary:
    """Compute Grad-CAM heatmaps for evaluated samples, save a visual grid, and log to TensorBoard."""

    layer_name, layer_module = resolve_target_layer(model, target_layer_name)
    if layer_module is None or not images:
        local_logger.warning("Skipping Grad-CAM for '%s': no Conv2d target layer or no samples.", backbone)
        return ExplainabilitySummary(backbone=backbone, target_layer=layer_name, num_samples=0, grid_path=None)

    os.makedirs(output_dir, exist_ok=True)
    num = len(images)
    cols = min(4, num)
    rows = math.ceil(num / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    with GradCAM(model=model, target_layer=layer_module) as cam_engine:
        for idx, img_t in enumerate(images):
            probs = y_probs[idx]
            target_cls = int(np.argmax(probs))
            cam = cam_engine.generate(img_t.to(device=device), target_class=target_cls)
            rgb = _tensor_to_rgb_uint8(img_t, denorm_fn=denorm_fn)
            overlay = overlay_cam_on_image(rgb, cam)
            ax = axes_flat[idx]
            ax.imshow(overlay)
            ax.axis("off")
            ax.set_title(f"GT:{int(y_true[idx])} | Pred:{target_cls} ({probs[target_cls]:.2f})", fontsize=9)

    for idx in range(num, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle(f"Grad-CAM ({backbone} @ {layer_name})", fontsize=11)
    fig.tight_layout()

    grid_path = os.path.join(output_dir, f"gradcam_{backbone}.png")
    fig.savefig(grid_path, dpi=120)
    if tb_writer is not None:
        tb_writer.add_figure(f"Explainability/GradCAM ({backbone})", fig, step)
    plt.close(fig)

    local_logger.info("Saved Grad-CAM explainability grid to %s", grid_path)
    return ExplainabilitySummary(backbone=backbone, target_layer=layer_name, num_samples=num, grid_path=grid_path)


def save_classification_error_analysis(
    images: list[torch.Tensor],
    y_true: np.ndarray,
    y_probs: np.ndarray,
    output_dir: str,
    backbone: str,
    top_k: int = 16,
    denorm_fn: Callable | None = None,
    tb_writer: Any = None,
    step: int = 0,
) -> ErrorAnalysisReport:
    """Generate per-class PR curves, top-K error gallery, and a JSON error-analysis report."""

    os.makedirs(output_dir, exist_ok=True)
    num_samples, num_classes = y_probs.shape

    # 1. Per-class Precision-Recall curves & metrics
    pr_fig = plt.figure(figsize=(8, 6))
    per_class_entries: list[ClassMetricsEntry] = []

    y_pred_cls = y_probs.argmax(axis=1)
    macro_f1 = float(f1_score(y_true, y_pred_cls, average="macro", zero_division=0))
    prec_arr, rec_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred_cls, labels=list(range(num_classes)), average=None, zero_division=0
    )

    for cls_idx in range(num_classes):
        bin_t = (y_true == cls_idx).astype(int)
        ap_val: float | None = None
        if int(bin_t.sum()) > 0:
            precision_pts, recall_pts, _ = precision_recall_curve(bin_t, y_probs[:, cls_idx])
            ap_val = float(average_precision_score(bin_t, y_probs[:, cls_idx]))
            plt.plot(recall_pts, precision_pts, label=f"Class {cls_idx} (AP={ap_val:.2f})")
        per_class_entries.append(
            ClassMetricsEntry(
                class_id=cls_idx,
                precision=round(float(prec_arr[cls_idx]), 4),
                recall=round(float(rec_arr[cls_idx]), 4),
                f1=round(float(f1_arr[cls_idx]), 4),
                average_precision=round(ap_val, 4) if ap_val is not None else None,
                support=int(sup_arr[cls_idx]),
            )
        )

    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.05)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Per-Class Precision-Recall Curves ({backbone})")
    if num_classes <= 12:
        plt.legend(loc="lower left", fontsize=8)
    pr_curve_path = os.path.join(output_dir, f"pr_curves_{backbone}.png")
    pr_fig.savefig(pr_curve_path, dpi=120)
    if tb_writer is not None:
        tb_writer.add_figure(f"ErrorAnalysis/PR_Curves ({backbone})", pr_fig, step)
    plt.close(pr_fig)

    # 2. Identify highest-confidence errors
    errors: list[ErrorSample] = []
    for idx in range(num_samples):
        if int(y_pred_cls[idx]) != int(y_true[idx]):
            conf = float(y_probs[idx, y_pred_cls[idx]])
            errors.append(
                ErrorSample(
                    sample_index=idx,
                    true_label=int(y_true[idx]),
                    pred_label=int(y_pred_cls[idx]),
                    confidence=round(conf, 4),
                    error_score=round(conf, 4),
                )
            )

    errors.sort(key=lambda e: e.error_score, reverse=True)
    top_errors = errors[:top_k]

    # 3. Render failure gallery if errors exist and images were captured
    gallery_path: str | None = None
    if top_errors and images:
        n_err = len(top_errors)
        cols = min(4, n_err)
        rows = math.ceil(n_err / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.2 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for plot_idx, err in enumerate(top_errors):
            ax = axes_flat[plot_idx]
            if err.sample_index < len(images):
                rgb = _tensor_to_rgb_uint8(images[err.sample_index], denorm_fn=denorm_fn)
                ax.imshow(rgb)
            ax.axis("off")
            ax.set_title(
                f"#{err.sample_index} T:{err.true_label} P:{err.pred_label} ({err.confidence:.2f})", fontsize=8
            )
        for plot_idx in range(n_err, len(axes_flat)):
            axes_flat[plot_idx].axis("off")
        fig.suptitle(f"Top Misclassifications ({backbone})", fontsize=11)
        fig.tight_layout()
        gallery_path = os.path.join(output_dir, f"error_gallery_{backbone}.png")
        fig.savefig(gallery_path, dpi=120)
        if tb_writer is not None:
            tb_writer.add_figure(f"ErrorAnalysis/Gallery ({backbone})", fig, step)
        plt.close(fig)

    report_path = os.path.join(output_dir, f"error_analysis_{backbone}.json")
    report = ErrorAnalysisReport(
        backbone=backbone,
        num_samples=num_samples,
        num_errors=len(errors),
        error_rate=round(len(errors) / max(1, num_samples), 4),
        macro_f1=round(macro_f1, 4),
        per_class_metrics=per_class_entries,
        top_errors=top_errors,
        pr_curve_path=pr_curve_path,
        gallery_path=gallery_path,
        report_path=report_path,
    )
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report.model_dump(mode="json"), handle, indent=2)

    local_logger.info(
        "Saved classification error analysis for '%s': %d/%d errors (%.2f%%) -> %s",
        backbone,
        report.num_errors,
        report.num_samples,
        report.error_rate * 100.0,
        report_path,
    )
    return report


def save_detection_error_analysis(
    images: list[torch.Tensor],
    predictions: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    output_dir: str,
    backbone: str,
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
    top_k: int = 8,
    tb_writer: Any = None,
    step: int = 0,
) -> DetectionErrorReport:
    """Analyze detection false positives & false negatives and save a JSON report + error gallery."""

    from vision_trains.core.model.detector import _draw_detection_sample  # pylint: disable=import-outside-toplevel

    os.makedirs(output_dir, exist_ok=True)
    entries: list[DetectionErrorEntry] = []
    total_fp = 0
    total_fn = 0

    for idx, (pred, tgt) in enumerate(zip(predictions, targets)):
        gt_boxes = tgt["boxes"].detach().cpu()
        gt_labels = tgt["labels"].detach().cpu()
        scores = pred["scores"].detach().cpu()
        keep = scores >= score_threshold
        pred_boxes = pred["boxes"].detach().cpu()[keep]
        pred_labels = pred["labels"].detach().cpu()[keep]
        pred_scores = scores[keep]

        matched_gt: set[int] = set()
        fp_count = 0
        max_fp_score = 0.0

        order = torch.argsort(pred_scores, descending=True)
        for p_i in order.tolist():
            p_box = pred_boxes[p_i : p_i + 1]
            p_lbl = int(pred_labels[p_i].item())
            p_score = float(pred_scores[p_i].item())

            if gt_boxes.numel() == 0:
                fp_count += 1
                max_fp_score = max(max_fp_score, p_score)
                continue

            ious = box_iou(p_box, gt_boxes)[0]
            best_gt = -1
            best_iou = 0.0
            for g_i in range(gt_boxes.shape[0]):
                if g_i in matched_gt or int(gt_labels[g_i].item()) != p_lbl:
                    continue
                iou_val = float(ious[g_i].item())
                if iou_val >= iou_threshold and iou_val > best_iou:
                    best_iou = iou_val
                    best_gt = g_i

            if best_gt >= 0:
                matched_gt.add(best_gt)
            else:
                fp_count += 1
                max_fp_score = max(max_fp_score, p_score)

        fn_count = int(gt_boxes.shape[0]) - len(matched_gt)
        total_fp += fp_count
        total_fn += fn_count
        if fp_count > 0 or fn_count > 0:
            entries.append(
                DetectionErrorEntry(
                    sample_index=idx,
                    num_ground_truth=int(gt_boxes.shape[0]),
                    num_predictions=int(pred_boxes.shape[0]),
                    false_positives=fp_count,
                    false_negatives=fn_count,
                    max_fp_score=round(max_fp_score, 4),
                )
            )

    entries.sort(key=lambda e: (e.false_positives + e.false_negatives, e.max_fp_score), reverse=True)
    worst = entries[:top_k]

    gallery_path: str | None = None
    if worst and images:
        n_err = len(worst)
        cols = min(4, n_err)
        rows = math.ceil(n_err / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for plot_idx, entry in enumerate(worst):
            ax = axes_flat[plot_idx]
            if entry.sample_index < len(images):
                rendered = _draw_detection_sample(
                    image=images[entry.sample_index],
                    target=targets[entry.sample_index],
                    prediction=predictions[entry.sample_index],
                    score_threshold=score_threshold,
                )
                ax.imshow(rendered.permute(1, 2, 0).numpy())
            ax.axis("off")
            ax.set_title(f"#{entry.sample_index} FP:{entry.false_positives} FN:{entry.false_negatives}", fontsize=9)
        for plot_idx in range(n_err, len(axes_flat)):
            axes_flat[plot_idx].axis("off")
        fig.suptitle(f"Detection Error Gallery ({backbone})", fontsize=11)
        fig.tight_layout()
        gallery_path = os.path.join(output_dir, f"detection_error_gallery_{backbone}.png")
        fig.savefig(gallery_path, dpi=120)
        if tb_writer is not None:
            tb_writer.add_figure(f"ErrorAnalysis/DetectionGallery ({backbone})", fig, step)
        plt.close(fig)

    report_path = os.path.join(output_dir, f"detection_error_analysis_{backbone}.json")
    report = DetectionErrorReport(
        backbone=backbone,
        num_samples=len(targets),
        total_false_positives=total_fp,
        total_false_negatives=total_fn,
        worst_samples=worst,
        gallery_path=gallery_path,
        report_path=report_path,
    )
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report.model_dump(mode="json"), handle, indent=2)

    local_logger.info(
        "Saved detection error analysis for '%s': FP=%d, FN=%d -> %s",
        backbone,
        total_fp,
        total_fn,
        report_path,
    )
    return report
