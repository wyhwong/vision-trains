import os
from pathlib import Path
from typing import Callable

from vision_trains.core import ModelInterface
from vision_trains.data_structures.configs import PipelineConfig
from vision_trains.utils.file import load_yml


def test_detection_evaluation(
    tmp_path: Path,
    tests_dir: Path,
    make_mini_detection_dataset: Callable[[Path, int], str],
) -> None:
    """Test fast end-to-end object detection evaluation with error analysis enabled."""

    mini_dataset = make_mini_detection_dataset(tmp_path / "mini_det_eval", 2)

    content = load_yml(str(tests_dir / "test_data" / "detection_pipeline_config_only_eval.yml"))
    content["evaluation"]["evalset_dir"] = mini_dataset
    content["evaluation"]["enable_error_analysis"] = True
    detection_eval_config = PipelineConfig(**content)

    output_dir = str(tmp_path / "output_detection_eval")
    model_interface = ModelInterface(
        preprocessing_config=detection_eval_config.preprocessing,
        task=detection_eval_config.task,
    )

    model_interface.evaluate(
        evaluation_config=detection_eval_config.evaluation,  # type: ignore[arg-type]
        dataloader_config=detection_eval_config.dataloader,
        output_dir=output_dir,
    )

    dirpath = f"{output_dir}/eval-{detection_eval_config.evaluation.name}"  # type: ignore[union-attr]
    assert os.path.exists(dirpath)

    version = os.listdir(dirpath)[0]
    version_dir = f"{dirpath}/{version}"
    assert os.path.exists(f"{version_dir}/evaluation.yml")
    assert os.path.exists(f"{version_dir}/hparams.yaml")
    assert any(name.startswith("detection_error_analysis_") for name in os.listdir(version_dir))
