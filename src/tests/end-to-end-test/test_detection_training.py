import os
from pathlib import Path
from typing import Callable

from vision_trains.constants import Criterion
from vision_trains.core import ModelInterface
from vision_trains.data_structures.configs import PipelineConfig
from vision_trains.utils.file import load_yml


def test_detection_training(
    tmp_path: Path,
    tests_dir: Path,
    make_mini_detection_dataset: Callable[[Path, int], str],
) -> None:
    """Test fast end-to-end object detection training with validation loss & mAP checkpointing."""

    mini_dataset = make_mini_detection_dataset(tmp_path / "mini_det", 2)

    content = load_yml(str(tests_dir / "test_data" / "detection_pipeline_config_only_train.yml"))
    content["training"]["trainset_dir"] = mini_dataset
    content["training"]["valset_dir"] = mini_dataset
    content["training"]["criterion"] = Criterion.MAP
    detection_config = PipelineConfig(**content)

    output_dir = str(tmp_path / "output_detection_train")
    model_interface = ModelInterface(
        preprocessing_config=detection_config.preprocessing,
        task=detection_config.task,
    )

    model_interface.train(
        model_config=detection_config.model,  # type: ignore[arg-type]
        training_config=detection_config.training,  # type: ignore[arg-type]
        dataloader_config=detection_config.dataloader,
        output_dir=output_dir,
    )

    dirpath = f"{output_dir}/train-{detection_config.training.name}"  # type: ignore[union-attr]
    assert os.path.exists(dirpath)

    version = os.listdir(dirpath)[0]
    version_dir = f"{dirpath}/{version}"
    assert len(os.listdir(version_dir)) == 5
    assert os.path.exists(f"{version_dir}/training.yml")
    assert os.path.exists(f"{version_dir}/hparams.yaml")
    assert os.path.exists(f"{version_dir}/best.ckpt")
    assert os.path.exists(f"{version_dir}/last.ckpt")
