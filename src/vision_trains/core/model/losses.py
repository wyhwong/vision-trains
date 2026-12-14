"""Classification loss functions and batch-level MixUp / CutMix augmentations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vision_trains import constants as C


class FocalLoss(nn.Module):
    """Multi-class focal loss supporting hard integer labels, soft MixUp/CutMix targets,
    optional per-class weights, and label smoothing.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", weight.float() if weight is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss."""

        weight = self.weight.to(device=logits.device, dtype=logits.dtype) if self.weight is not None else None
        if targets.ndim == 2:
            # Soft targets (e.g. MixUp / CutMix)
            log_probs = F.log_softmax(logits, dim=1)
            probs = log_probs.exp()
            focal_mod = (1.0 - probs).clamp(min=0.0) ** self.gamma
            per_class = -targets.to(dtype=logits.dtype) * focal_mod * log_probs
            if weight is not None:
                per_class = per_class * weight.unsqueeze(0)
            return per_class.sum(dim=1).mean()

        ce_loss = F.cross_entropy(
            logits,
            targets.long(),
            weight=weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # Compute p_t from unsmoothed probabilities for stable focal modulation
        log_pt = F.log_softmax(logits, dim=1).gather(1, targets.long().unsqueeze(1)).squeeze(1)
        p_t = log_pt.exp()
        modulating = (1.0 - p_t).clamp(min=0.0) ** self.gamma
        return (modulating * ce_loss).mean()


class SoftTargetCrossEntropy(nn.Module):
    """Cross-entropy wrapper supporting both integer class labels and soft MixUp/CutMix targets."""

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", weight.float() if weight is not None else None, persistent=False)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss for hard or soft targets."""

        weight = self.weight.to(device=logits.device, dtype=logits.dtype) if self.weight is not None else None
        if targets.ndim == 2:
            targets_f = targets.to(dtype=logits.dtype)
            if self.label_smoothing > 0.0:
                num_classes = logits.shape[1]
                targets_f = targets_f * (1.0 - self.label_smoothing) + self.label_smoothing / num_classes
            log_probs = F.log_softmax(logits, dim=1)
            per_class = -targets_f * log_probs
            if weight is not None:
                per_class = per_class * weight.unsqueeze(0)
            return per_class.sum(dim=1).mean()

        return F.cross_entropy(
            logits,
            targets.long(),
            weight=weight,
            label_smoothing=self.label_smoothing,
        )


def build_classification_loss(
    loss_type: C.LossType | None = None,
    class_weights: list[float] | None = None,
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Build the configured classification loss module."""

    resolved_loss = loss_type or C.LossType.CROSS_ENTROPY
    w_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None

    if resolved_loss is C.LossType.FOCAL:
        return FocalLoss(
            gamma=focal_gamma,
            weight=w_tensor,
            label_smoothing=label_smoothing,
        )
    return SoftTargetCrossEntropy(weight=w_tensor, label_smoothing=label_smoothing)


def _rand_bbox(height: int, width: int, lam: float) -> tuple[int, int, int, int]:
    """Sample a random CutMix bounding box ``(y1, x1, y2, x2)`` for retention ratio ``lam``."""

    cut_ratio = float(np.sqrt(max(0.0, 1.0 - lam)))
    cut_h = int(height * cut_ratio)
    cut_w = int(width * cut_ratio)

    cy = int(np.random.randint(0, height))
    cx = int(np.random.randint(0, width))

    y1 = int(np.clip(cy - cut_h // 2, 0, height))
    y2 = int(np.clip(cy + cut_h // 2, 0, height))
    x1 = int(np.clip(cx - cut_w // 2, 0, width))
    x2 = int(np.clip(cx + cut_w // 2, 0, width))
    return y1, x1, y2, x2


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply MixUp and/or CutMix augmentation to a training batch.

    When both ``mixup_alpha > 0`` and ``cutmix_alpha > 0``, randomly picks one per batch.
    Returns ``(augmented_x, soft_targets)``. If both alphas are ``<= 0`` or batch size ``< 2``,
    returns ``(x, y)`` unchanged.
    """

    if x.size(0) < 2 or (mixup_alpha <= 0.0 and cutmix_alpha <= 0.0):
        return x, y

    use_cutmix = False
    if mixup_alpha > 0.0 and cutmix_alpha > 0.0:
        use_cutmix = bool(np.random.rand() < 0.5)
    elif cutmix_alpha > 0.0:
        use_cutmix = True

    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=x.device)

    y_soft = F.one_hot(y.long(), num_classes=num_classes).float()

    if use_cutmix:
        _, _, height, width = x.shape
        y1, x1, y2, x2 = _rand_bbox(height, width, lam)
        mixed_x = x.clone()
        mixed_x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        area_ratio = ((y2 - y1) * (x2 - x1)) / float(max(1, height * width))
        lam = 1.0 - area_ratio
    else:
        mixed_x = lam * x + (1.0 - lam) * x[perm]

    mixed_y = lam * y_soft + (1.0 - lam) * y_soft[perm]
    return mixed_x, mixed_y
