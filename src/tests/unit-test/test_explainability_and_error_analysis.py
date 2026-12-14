"""Tests for Grad-CAM explainability and classification/detection error analysis."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from vision_trains import constants, registry
from vision_trains.core import ModelInterface
from vision_trains.core.model.explainability import (
    GradCAM,
    find_last_conv_layer,
    overlay_cam_on_image,
    resolve_target_layer,
    save_classification_error_analysis,
    save_detection_error_analysis,
    save_gradcam_grid,
)
from vision_trains.data_structures import configs as config


class _TinyConvClassifier(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(4, 6, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(6, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(self.pool(x).flatten(1))


def test_gradcam_and_layer_resolution(tmp_path: Path) -> None:
    """GradCAM generates normalized heatmaps, overlays, and saved visual grids."""

    model = _TinyConvClassifier(num_classes=2)
    name, layer = find_last_conv_layer(model)
    assert name == "conv2" and layer is model.conv2

    explicit_name, explicit_layer = resolve_target_layer(model, "conv1")
    assert explicit_name == "conv1" and explicit_layer is model.conv1

    with pytest.raises(ValueError):
        resolve_target_layer(model, "nonexistent.layer")

    img = torch.rand(3, 24, 24)
    with GradCAM(model=model, target_layer=model.conv2) as cam_engine:
        heatmap = cam_engine.generate(img, target_class=1)
    assert heatmap.shape == (24, 24)
    assert float(heatmap.min()) >= 0.0 and float(heatmap.max()) <= 1.0

    rgb = (np.random.rand(24, 24, 3) * 255).astype(np.uint8)
    blended = overlay_cam_on_image(rgb, heatmap)
    assert blended.shape == (24, 24, 3) and blended.dtype == np.uint8

    summary = save_gradcam_grid(
        model=model,
        images=[img, torch.rand(3, 24, 24)],
        y_true=np.array([0, 1]),
        y_probs=np.array([[0.8, 0.2], [0.3, 0.7]]),
        output_dir=str(tmp_path),
        backbone="tiny_conv",
    )
    assert summary.num_samples == 2
    assert summary.target_layer == "conv2"
    assert summary.grid_path is not None and os.path.isfile(summary.grid_path)


def test_classification_and_detection_error_analysis(tmp_path: Path) -> None:
    """Classification and detection error analyses emit JSON reports and visual galleries."""

    imgs = [torch.rand(3, 24, 24) for _ in range(4)]

    # Classification error analysis (2 misclassifications)
    sl_report = save_classification_error_analysis(
        images=imgs,
        y_true=np.array([0, 1, 0, 1]),
        y_probs=np.array([[0.9, 0.1], [0.85, 0.15], [0.2, 0.8], [0.1, 0.9]]),
        output_dir=str(tmp_path / "sl"),
        backbone="tiny_sl",
        top_k=4,
    )
    assert sl_report.num_errors == 2
    assert sl_report.top_errors[0].confidence >= sl_report.top_errors[1].confidence
    assert sl_report.pr_curve_path and os.path.isfile(sl_report.pr_curve_path)
    assert sl_report.gallery_path and os.path.isfile(sl_report.gallery_path)
    assert sl_report.report_path and os.path.isfile(sl_report.report_path)

    # Detection error analysis (1 FP + 1 FN)
    det_preds = [
        {
            "boxes": torch.tensor([[2.0, 2.0, 12.0, 12.0], [14.0, 14.0, 22.0, 22.0]]),
            "labels": torch.tensor([1, 1], dtype=torch.long),
            "scores": torch.tensor([0.92, 0.88]),
        },
        {
            "boxes": torch.zeros((0, 4)),
            "labels": torch.zeros((0,), dtype=torch.long),
            "scores": torch.zeros((0,)),
        },
    ]
    det_tgts = [
        {"boxes": torch.tensor([[2.0, 2.0, 12.0, 12.0]]), "labels": torch.tensor([1], dtype=torch.long)},
        {"boxes": torch.tensor([[4.0, 4.0, 18.0, 18.0]]), "labels": torch.tensor([1], dtype=torch.long)},
    ]
    det_report = save_detection_error_analysis(
        images=imgs[:2],
        predictions=det_preds,
        targets=det_tgts,
        output_dir=str(tmp_path / "det"),
        backbone="tiny_det",
        score_threshold=0.5,
        iou_threshold=0.5,
    )
    assert det_report.total_false_positives == 1
    assert det_report.total_false_negatives == 1
    assert det_report.gallery_path and os.path.isfile(det_report.gallery_path)
    assert det_report.report_path and os.path.isfile(det_report.report_path)


def test_evaluate_integration_with_explainability_and_error_analysis(tmp_path: Path) -> None:
    """ModelInterface.evaluate() produces Grad-CAM and error-analysis artifacts when enabled."""

    registry.register_classifier(
        "eval_tiny_cnn", builder=lambda num_classes: _TinyConvClassifier(num_classes), overwrite=True
    )
    try:
        tests_dir = Path(__file__).resolve().parent.parent
        dataset_dir = str(tests_dir / "test_dataset")
        preproc = config.PreprocessingConfig(
            mean=[0.5, 0.5, 0.5],
            std=[0.25, 0.25, 0.25],
            resize_config=config.ResizeConfig(width=24, height=24),
        )
        dl_cfg = config.DataloaderConfig(batch_size=4, num_workers=0)
        eval_cfg = config.EvaluationConfig(
            name="diag_eval",
            evalset_dir=dataset_dir,
            device="cpu",
            enable_explainability=True,
            enable_error_analysis=True,
            explainability_num_samples=4,
            error_analysis_top_k=4,
            models=[config.ModelConfig(backbone="eval_tiny_cnn", num_classes=2, weights=None)],
        )

        out_dir = tmp_path / "eval_out"
        interface = ModelInterface(preprocessing_config=preproc, task=constants.TaskType.CLASSIFICATION)
        interface.evaluate(evaluation_config=eval_cfg, dataloader_config=dl_cfg, output_dir=str(out_dir))

        gradcam_files = list(out_dir.rglob("gradcam_eval_tiny_cnn.png"))
        report_files = list(out_dir.rglob("error_analysis_eval_tiny_cnn.json"))
        pr_files = list(out_dir.rglob("pr_curves_eval_tiny_cnn.png"))
        assert len(gradcam_files) == 1
        assert len(report_files) == 1
        assert len(pr_files) == 1

        with open(report_files[0], encoding="utf-8") as handle:
            parsed = json.load(handle)
        assert parsed["backbone"] == "eval_tiny_cnn"
        assert parsed["num_samples"] > 0
    finally:
        registry.unregister_backbone("eval_tiny_cnn")
