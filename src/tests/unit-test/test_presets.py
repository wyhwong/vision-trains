import os
from pathlib import Path

import pytest
from click.testing import CliRunner

from vision_trains import constants, preset
from vision_trains.__main__ import cli
from vision_trains.utils.file import load_yml


def test_list_presets_all_and_by_category() -> None:
    """Verify preset discovery across all categories."""

    all_names = preset.list_presets()
    cls_names = preset.list_presets("classification")
    det_names = preset.list_presets("detection")
    dep_names = preset.list_presets("deployment")

    assert len(cls_names) >= 3
    assert len(det_names) >= 4
    assert len(dep_names) >= 3
    assert sorted(cls_names + det_names + dep_names) == all_names

    with pytest.raises(ValueError):
        preset.list_presets("unknown_category")


def test_classification_presets_validate_as_pipeline_config() -> None:
    """Every classification preset builds a valid PipelineConfig."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    cls_dataset = f"{tests_dir}/test_dataset"
    for name in preset.list_presets("classification"):
        cfg = preset.get_pipeline_preset(
            name=name,
            trainset_dir=cls_dataset,
            valset_dir=cls_dataset,
            evalset_dir=cls_dataset,
            num_classes=2,
        )
        assert cfg.task is constants.TaskType.CLASSIFICATION
        assert cfg.enable_training is True
        assert cfg.enable_evaluation is True


def test_detection_presets_validate_as_pipeline_config() -> None:
    """Every detection preset builds a valid PipelineConfig."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    det_dataset = f"{tests_dir}/test_detection_dataset"
    for name in preset.list_presets("detection"):
        cfg = preset.get_pipeline_preset(
            name=name,
            trainset_dir=det_dataset,
            valset_dir=det_dataset,
            evalset_dir=det_dataset,
            num_classes=2,
        )
        assert cfg.task is constants.TaskType.DETECTION
        assert cfg.enable_training is True
        assert cfg.enable_evaluation is True


def test_deployment_presets_validate_as_inference_config() -> None:
    """Every deployment preset builds a valid InferenceConfig."""

    for name in preset.list_presets("deployment"):
        cfg = preset.get_deployment_preset(name=name, source=0, det_num_classes=2, cls_num_classes=2, device="cpu")
        assert cfg.detector is not None or cfg.classifier is not None
        if cfg.detector is not None:
            assert cfg.detector.backbone.is_detector
        if cfg.classifier is not None:
            assert cfg.classifier.backbone.is_classifier


def test_unknown_preset_raises_value_error() -> None:
    """Requesting a nonexistent preset or wrong preset category raises ValueError."""

    with pytest.raises(ValueError):
        preset.get_preset("does_not_exist")
    with pytest.raises(ValueError):
        preset.get_pipeline_preset("deploy_realtime_fast", trainset_dir=".", valset_dir=".")
    with pytest.raises(ValueError):
        preset.get_deployment_preset("classification_fast_cpu")


def test_export_preset_yml_and_cli_commands(tmp_path: Path) -> None:
    """Test exporting presets to YAML via Python API and CLI."""

    runner = CliRunner()
    res_list = runner.invoke(cli, ["preset", "list", "--category", "deployment"])
    assert res_list.exit_code == 0
    assert "deploy_realtime_fast" in res_list.output

    out_yml = tmp_path / "starter.yml"
    res_export = runner.invoke(cli, ["preset", "export", "-n", "deploy_realtime_fast", "-o", str(out_yml)])
    assert res_export.exit_code == 0
    assert out_yml.is_file()
    loaded = load_yml(str(out_yml))
    assert loaded["detector"]["backbone"] == "fasterrcnn_mobilenet_v3_large_320_fpn"
