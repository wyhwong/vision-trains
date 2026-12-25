"""Tests for ModelExporter and the `vision-trains export` CLI command."""

from pathlib import Path

import pytest
import torch
from click.testing import CliRunner
from torch import nn

from vision_trains import constants, registry
from vision_trains.__main__ import cli
from vision_trains.core import ModelInterface
from vision_trains.data_structures import ExportConfig, ModelConfig


class _ExportableMiniCNN(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(torch.relu(self.conv(x))).flatten(1))


@pytest.fixture(autouse=True)
def _register_export_model():
    registry.register_classifier(
        "export_mini_cnn",
        builder=lambda num_classes: _ExportableMiniCNN(num_classes),
        overwrite=True,
    )
    yield
    registry.unregister_backbone("export_mini_cnn")


def test_model_exporter_onnx_torch_export_and_quantized(tmp_path: Path) -> None:
    """ModelExporter exports ONNX, torch.export (.pt2), and dynamically quantized INT8 artifacts."""

    model_cfg = ModelConfig(backbone="export_mini_cnn", num_classes=3, weights=None)

    # 1. ONNX
    onnx_out = tmp_path / "mini.onnx"
    res_onnx = ModelInterface.export(
        ExportConfig(
            model=model_cfg,
            output_path=str(onnx_out),
            export_format=constants.ExportFormat.ONNX,
            input_height=32,
            input_width=32,
        )
    )
    assert onnx_out.is_file()
    assert res_onnx.file_size_bytes > 0
    assert res_onnx.validated is True
    assert res_onnx.input_shape == [1, 3, 32, 32]

    # 2. torch.export (ExportedProgram)
    pt2_out = tmp_path / "mini.pt2"
    res_pt2 = ModelInterface.export(
        ExportConfig(
            model=model_cfg,
            output_path=str(pt2_out),
            export_format=constants.ExportFormat.TORCH_EXPORT,
            input_height=32,
            input_width=32,
        )
    )
    assert pt2_out.is_file()
    assert res_pt2.validated is True
    loaded_ep = torch.export.load(str(pt2_out))
    assert loaded_ep.module()(torch.rand(2, 3, 32, 32)).shape == (2, 3)

    # 3. Dynamic INT8 Quantization
    q_out = tmp_path / "mini_int8.pt"
    res_q = ModelInterface.export(
        ExportConfig(
            model=model_cfg,
            output_path=str(q_out),
            export_format=constants.ExportFormat.QUANTIZED_DYNAMIC,
            input_height=32,
            input_width=32,
        )
    )
    assert q_out.is_file()
    assert res_q.validated is True


def test_cli_export_command_with_flags_and_pipeline_yml(tmp_path: Path) -> None:
    """Test `vision-trains export` via explicit flags and via `-c pipeline.yml`."""

    runner = CliRunner()

    # 1. Direct CLI flags (torch.export)
    out_pt2 = tmp_path / "cli_model.pt2"
    res = runner.invoke(
        cli,
        [
            "export",
            "--backbone",
            "export_mini_cnn",
            "--num-classes",
            "2",
            "--format",
            "torch_export",
            "--height",
            "24",
            "--width",
            "24",
            "-o",
            str(out_pt2),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_pt2.is_file()
    assert "Exported 'export_mini_cnn'" in res.output

    # 2. From existing pipeline YAML config (ONNX)
    tests_dir = Path(__file__).resolve().parent.parent
    pipeline_yml = tests_dir / "test_data" / "pipeline_config_only_train.yml"
    out_onnx = tmp_path / "from_yml.onnx"
    res_yml = runner.invoke(
        cli,
        [
            "export",
            "-c",
            str(pipeline_yml),
            "--format",
            "onnx",
            "-o",
            str(out_onnx),
        ],
    )
    assert res_yml.exit_code == 0, res_yml.output
    assert out_onnx.is_file()

    # 3. Error when neither config nor backbone/num-classes provided
    res_err = runner.invoke(cli, ["export", "-o", str(tmp_path / "bad.onnx")])
    assert res_err.exit_code != 0


def test_training_onnx_export_and_exporter_edge_cases(tmp_path: Path, tests_dir: Path) -> None:
    """Cover ModelFacade ONNX export during training and ExportConfig validation."""

    from vision_trains.data_structures import configs as cfg_mod  # pylint: disable=import-outside-toplevel

    ds_dir = str(tests_dir / "test_dataset")
    preproc = cfg_mod.PreprocessingConfig(
        mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25], resize_config=cfg_mod.ResizeConfig(width=24, height=24)
    )
    dl_cfg = cfg_mod.DataloaderConfig(batch_size=4, num_workers=0)
    model_cfg = ModelConfig(backbone="export_mini_cnn", num_classes=2, weights=None)
    train_cfg = cfg_mod.TrainingConfig(
        name="onnx_export_test",
        num_epochs=1,
        device="cpu",
        trainset_dir=ds_dir,
        valset_dir=ds_dir,
        export_best_as_onnx=True,
        export_last_as_onnx=True,
        class_weights="auto",
        optimizer=cfg_mod.OptimizerConfig(name=constants.OptimizerType.ADAM, lr=1e-3),
        scheduler=cfg_mod.SchedulerConfig(name=constants.SchedulerType.COSINE, lr_min=1e-5),
    )

    out_dir = tmp_path / "train_onnx"
    interface = ModelInterface(preprocessing_config=preproc, task=constants.TaskType.CLASSIFICATION)
    interface.train(
        training_config=train_cfg, model_config=model_cfg, dataloader_config=dl_cfg, output_dir=str(out_dir)
    )

    assert len(list(out_dir.rglob("best.onnx"))) == 1
    assert len(list(out_dir.rglob("last.onnx"))) == 1

    # Weighted sampler & class weights on ImageDataloader
    from vision_trains.core.loading import ImageDataloader  # pylint: disable=import-outside-toplevel

    dm = ImageDataloader(dataloader_config=cfg_mod.DataloaderConfig(batch_size=4, use_weighted_sampler=True))
    with pytest.raises(ValueError):
        dm.compute_class_weights()
    dm.setup_for_training(ds_dir, ds_dir, test_dir=ds_dir)
    assert isinstance(dm.train_dataloader().sampler, torch.utils.data.WeightedRandomSampler)
    assert len(dm.compute_class_weights()) == 2
    assert dm.test_dataloader() is not None

    # Empty output_path rejected by ExportConfig
    with pytest.raises(ValueError):
        ExportConfig(model=model_cfg, output_path="   ")
