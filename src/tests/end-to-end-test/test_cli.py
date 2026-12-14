import os

from click.testing import CliRunner

from vision_trains.__main__ import cli


def test_cli_get_output_mapping_classification() -> None:
    """Test CLI get-output-mapping on classification dataset."""

    dataset_dir = f"{os.path.dirname(os.path.dirname(__file__))}/test_dataset"
    runner = CliRunner()
    result = runner.invoke(cli, ["get-output-mapping", "-d", dataset_dir])
    assert result.exit_code == 0
    assert "'cats': 0" in result.output
    assert "'dogs': 1" in result.output


def test_cli_get_output_mapping_detection() -> None:
    """Test CLI get-output-mapping on COCO detection dataset."""

    dataset_dir = f"{os.path.dirname(os.path.dirname(__file__))}/test_detection_dataset"
    runner = CliRunner()
    result = runner.invoke(cli, ["get-output-mapping", "-d", dataset_dir])
    assert result.exit_code == 0
    assert "'cat': 1" in result.output
    assert "'dog': 2" in result.output


def test_cli_compute_mean_and_std_detection() -> None:
    """Test CLI compute-mean-and-std on COCO detection dataset."""

    dataset_dir = f"{os.path.dirname(os.path.dirname(__file__))}/test_detection_dataset"
    runner = CliRunner()
    result = runner.invoke(cli, ["compute-mean-and-std", "-d", dataset_dir])
    assert result.exit_code == 0
    assert "Mean:" in result.output
    assert "Std:" in result.output
