import os
from pathlib import Path

import pytest

from vision_trains.core import ModelInterface
from vision_trains.data_structures.configs import PipelineConfig
from vision_trains.utils.file import load_yml


@pytest.fixture(name="config")
def config_path_fixture() -> PipelineConfig:
    """Return the default configuration path."""

    tests_dir = os.path.dirname(os.path.dirname(__file__))
    config_path = f"{tests_dir}/test_data/pipeline_config_only_train.yml"
    content = load_yml(config_path)

    content["training"]["trainset_dir"] = f"{tests_dir}/test_dataset/"
    content["training"]["valset_dir"] = f"{tests_dir}/test_dataset/"

    return PipelineConfig(**content)


def test_training(config: PipelineConfig, tmp_path: Path) -> None:
    """Test the training function."""

    output_dir = str(tmp_path / "output")
    model_interface = ModelInterface(preprocessing_config=config.preprocessing)

    model_interface.train(
        model_config=config.model,  # type: ignore[arg-type]
        training_config=config.training,  # type: ignore[arg-type]
        dataloader_config=config.dataloader,
        output_dir=output_dir,
    )

    dirpath = f"{output_dir}/train-{config.training.name}"  # type: ignore[union-attr]
    assert os.path.exists(dirpath)
    version = os.listdir(dirpath)[0]
    assert len(os.listdir(f"{dirpath}/{version}")) == 5
    assert os.path.exists(f"{dirpath}/{version}/training.yml")
    assert os.path.exists(f"{dirpath}/{version}/hparams.yaml")
    assert os.path.exists(f"{dirpath}/{version}/best.ckpt")
    assert os.path.exists(f"{dirpath}/{version}/last.ckpt")
