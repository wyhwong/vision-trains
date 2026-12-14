import numpy as np
import torch
from torchvision.ops import box_iou

from vision_trains.constants import COCO_IOU_THRESHOLDS
from vision_trains.data_structures import DetectionMetricsResult


def compute_average_precision(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute all-point interpolated Average Precision (Pascal VOC 2010+ / COCO style)."""

    if recalls.size == 0 or precisions.size == 0:
        return 0.0

    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))

    for idx in range(mpre.size - 1, 0, -1):
        mpre[idx - 1] = max(mpre[idx - 1], mpre[idx])

    change_points = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change_points + 1] - mrec[change_points]) * mpre[change_points + 1]))
    return ap


def _collect_class_data(
    predictions: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    class_id: int,
) -> tuple[list[tuple[int, float, torch.Tensor]], dict[int, torch.Tensor], int]:
    """Extract sorted predictions and ground-truth boxes for a single foreground class."""

    class_preds: list[tuple[int, float, torch.Tensor]] = []
    gt_by_image: dict[int, torch.Tensor] = {}
    total_gt = 0

    for img_idx, (pred, target) in enumerate(zip(predictions, targets)):
        gt_mask = target["labels"] == class_id
        gt_boxes = target["boxes"][gt_mask].detach().cpu().float()
        gt_by_image[img_idx] = gt_boxes
        total_gt += int(gt_boxes.shape[0])

        pred_mask = pred["labels"] == class_id
        pred_boxes = pred["boxes"][pred_mask].detach().cpu().float()
        pred_scores = pred["scores"][pred_mask].detach().cpu().float()
        for box, score in zip(pred_boxes, pred_scores):
            class_preds.append((img_idx, float(score.item()), box))

    class_preds.sort(key=lambda item: item[1], reverse=True)
    return class_preds, gt_by_image, total_gt


def _match_predictions(
    class_preds: list[tuple[int, float, torch.Tensor]],
    gt_by_image: dict[int, torch.Tensor],
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match sorted predictions greedily to ground-truth boxes at a given IoU threshold."""

    matched_flags: dict[int, np.ndarray] = {
        img_idx: np.zeros(boxes.shape[0], dtype=bool) for img_idx, boxes in gt_by_image.items()
    }
    tp = np.zeros(len(class_preds), dtype=np.float64)
    fp = np.zeros(len(class_preds), dtype=np.float64)

    for pred_idx, (img_idx, _, pred_box) in enumerate(class_preds):
        gt_boxes = gt_by_image[img_idx]
        if gt_boxes.shape[0] == 0:
            fp[pred_idx] = 1.0
            continue

        ious = box_iou(pred_box.unsqueeze(0), gt_boxes).squeeze(0).numpy()
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_threshold and not matched_flags[img_idx][best_gt]:
            tp[pred_idx] = 1.0
            matched_flags[img_idx][best_gt] = True
        else:
            fp[pred_idx] = 1.0

    return tp, fp


def _evaluate_class_at_iou(
    class_preds: list[tuple[int, float, torch.Tensor]],
    gt_by_image: dict[int, torch.Tensor],
    total_gt: int,
    iou_threshold: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute AP, recall curve, and precision curve for a single class and IoU threshold."""

    if total_gt == 0 or not class_preds:
        return 0.0, np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    tp, fp = _match_predictions(class_preds, gt_by_image, iou_threshold)
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)

    recalls = cum_tp / max(total_gt, 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, np.finfo(np.float64).eps)
    ap = compute_average_precision(recalls, precisions)
    return ap, recalls, precisions


def evaluate_detections(
    predictions: list[dict[str, torch.Tensor]],
    targets: list[dict[str, torch.Tensor]],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> DetectionMetricsResult:
    """Evaluate object detection predictions against ground-truth targets.

    Computes COCO-style ``mAP@0.50:0.95``, ``mAP@0.50``, ``mAP@0.75``, overall precision
    and recall at ``iou_threshold``, per-class AP at ``iou_threshold``, and Precision-Recall
    curves for each foreground class (1-indexed ``1..num_classes``).

    Args:
        predictions (list[dict[str, torch.Tensor]]): List of prediction dicts with ``boxes``, ``scores``, ``labels``.
        targets (list[dict[str, torch.Tensor]]): List of ground-truth dicts with ``boxes`` and ``labels``.
        num_classes (int): Number of foreground object classes (excluding background class 0).
        iou_threshold (float): IoU threshold used for per-class AP, precision, recall, and PR curves.

    Returns:
        DetectionMetricsResult: Aggregated evaluation metrics.
    """

    ap_per_iou: dict[float, list[float]] = {thr: [] for thr in COCO_IOU_THRESHOLDS}
    per_class_ap: dict[int, float] = {}
    pr_curves: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    class_precisions: list[float] = []
    class_recalls: list[float] = []

    for class_id in range(1, num_classes + 1):
        class_preds, gt_by_image, total_gt = _collect_class_data(predictions, targets, class_id)
        if total_gt == 0:
            per_class_ap[class_id] = 0.0
            pr_curves[class_id] = (np.array([], dtype=np.float64), np.array([], dtype=np.float64))
            continue

        for thr in COCO_IOU_THRESHOLDS:
            ap_thr, _, _ = _evaluate_class_at_iou(class_preds, gt_by_image, total_gt, thr)
            ap_per_iou[thr].append(ap_thr)

        ap_main, recalls, precisions = _evaluate_class_at_iou(class_preds, gt_by_image, total_gt, iou_threshold)
        per_class_ap[class_id] = ap_main
        pr_curves[class_id] = (recalls, precisions)
        class_precisions.append(float(precisions[-1]) if precisions.size > 0 else 0.0)
        class_recalls.append(float(recalls[-1]) if recalls.size > 0 else 0.0)

    mean_aps_by_iou = [float(np.mean(vals)) if vals else 0.0 for vals in ap_per_iou.values()]
    map_score = float(np.mean(mean_aps_by_iou)) if mean_aps_by_iou else 0.0
    map_50 = float(np.mean(ap_per_iou[0.5])) if ap_per_iou[0.5] else 0.0
    map_75 = float(np.mean(ap_per_iou[0.75])) if ap_per_iou[0.75] else 0.0

    return DetectionMetricsResult(
        map_score=map_score,
        map_50=map_50,
        map_75=map_75,
        precision=float(np.mean(class_precisions)) if class_precisions else 0.0,
        recall=float(np.mean(class_recalls)) if class_recalls else 0.0,
        per_class_ap=per_class_ap,
        pr_curves=pr_curves,
    )
