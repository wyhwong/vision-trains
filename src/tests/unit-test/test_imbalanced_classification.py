"""Tests for imbalanced classification utilities, Focal/CE losses, and MixUp/CutMix."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from vision_trains import constants, registry
from vision_trains.core import ModelInterface
from vision_trains.core.loading import ImageDataloader
from vision_trains.core.model.losses import apply_mixup_cutmix, build_classification_loss
from vision_trains.data_structures import configs as config


def _create_imbalanced_imagefolder(root: Path) -> None:
    counts = {"cat": 4, "dog": 2, "bird": 1}
    for cls_idx, (cls_name, count) in enumerate(counts.items()):
        cls_dir = root / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            arr = np.full((24, 24, 3), ((cls_idx * 70) + idx * 15) % 255, dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{idx}.png")


def test_losses_and_mixup_cutmix() -> None:
    """FocalLoss, SoftTargetCrossEntropy, and MixUp/CutMix run cleanly for classification."""

    logits = torch.randn(4, 3, requires_grad=True)
    hard_y = torch.tensor([0, 1, 2, 1], dtype=torch.long)

    # Focal loss + class weights + label smoothing
    sl_focal = build_classification_loss(
        loss_type=constants.LossType.FOCAL,
        class_weights=[1.0, 2.0, 1.5],
        label_smoothing=0.1,
        focal_gamma=2.0,
    )
    loss_val = sl_focal(logits, hard_y)
    assert loss_val.ndim == 0 and torch.isfinite(loss_val)

    # MixUp & CutMix soft targets
    x = torch.randn(4, 3, 16, 16)
    mx, my = apply_mixup_cutmix(x, hard_y, num_classes=3, mixup_alpha=0.4, cutmix_alpha=0.0)
    assert mx.shape == x.shape and my.shape == (4, 3)
    ce = build_classification_loss(loss_type=constants.LossType.CROSS_ENTROPY, label_smoothing=0.05)
    assert torch.isfinite(ce(logits, my))
    assert torch.isfinite(sl_focal(logits, my))

    cx, cy = apply_mixup_cutmix(x, hard_y, num_classes=3, mixup_alpha=0.0, cutmix_alpha=0.5)
    assert cx.shape == x.shape and cy.shape == (4, 3)
    assert torch.isfinite(ce(logits, cy))


def test_imbalanced_classification_end_to_end_train_and_eval(tmp_path: Path) -> None:
    """End-to-end 1-epoch imbalanced classification with Focal loss, weighted sampler, MixUp, auto weights, and F1."""

    class _FastMiniNet(nn.Module):
        def __init__(self, num_classes: int) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(4, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))

    registry.register_classifier("mini_imb_net", builder=lambda num_classes: _FastMiniNet(num_classes), overwrite=True)
    try:
        train_dir = tmp_path / "train"
        val_dir = tmp_path / "val"
        _create_imbalanced_imagefolder(train_dir)
        _create_imbalanced_imagefolder(val_dir)

        preproc = config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(width=24, height=24),
        )
        dl_cfg = config.DataloaderConfig(batch_size=3, num_workers=0, use_weighted_sampler=True)
        model_cfg = config.ModelConfig(backbone="mini_imb_net", num_classes=3, weights=None)
        train_cfg = config.TrainingConfig(
            name="imb_test",
            num_epochs=1,
            device="cpu",
            criterion=constants.Criterion.F1,
            trainset_dir=str(train_dir),
            valset_dir=str(val_dir),
            loss_type=constants.LossType.FOCAL,
            focal_gamma=2.0,
            class_weights="auto",
            label_smoothing=0.05,
            mixup_alpha=0.2,
            optimizer=config.OptimizerConfig(name=constants.OptimizerType.ADAM, lr=1e-3),
            scheduler=config.SchedulerConfig(name=constants.SchedulerType.COSINE, lr_min=1e-5),
        )

        pipeline_cfg = config.PipelineConfig(
            task=constants.TaskType.CLASSIFICATION,
            enable_training=True,
            enable_evaluation=False,
            preprocessing=preproc,
            dataloader=dl_cfg,
            model=model_cfg,
            training=train_cfg,
        )
        assert pipeline_cfg.task is constants.TaskType.CLASSIFICATION

        out_dir = tmp_path / "out"
        interface = ModelInterface(preprocessing_config=preproc, task=constants.TaskType.CLASSIFICATION)
        interface.train(
            training_config=train_cfg,
            model_config=model_cfg,
            dataloader_config=dl_cfg,
            output_dir=str(out_dir),
        )

        best_ckpts = list(out_dir.rglob("best.ckpt"))
        assert len(best_ckpts) == 1

        eval_cfg = config.EvaluationConfig(
            name="imb_eval",
            evalset_dir=str(val_dir),
            device="cpu",
            models=[
                config.ModelConfig(
                    backbone="mini_imb_net", num_classes=3, weights=None, checkpoint_path=str(best_ckpts[0])
                )
            ],
        )
        interface.evaluate(evaluation_config=eval_cfg, dataloader_config=dl_cfg, output_dir=str(out_dir))

        dm = ImageDataloader(dataloader_config=dl_cfg)
        dm.setup_for_training(str(train_dir), str(val_dir))
        train_loader = dm.train_dataloader()
        assert isinstance(train_loader.sampler, torch.utils.data.WeightedRandomSampler)
        weights = dm.compute_class_weights()
        assert len(weights) == 3 and all(w > 0 for w in weights)
    finally:
        registry.unregister_backbone("mini_imb_net")
