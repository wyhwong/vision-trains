import os

import numpy as np
import pytest

from vision_trains.core import ModelInterface


@pytest.fixture(name="dataset_path")
def dataset_path_fixture() -> str:
    """Return the default directory path"""

    return f"{os.path.dirname(os.path.dirname(__file__))}/test_dataset"


def test_compute_mean_and_std(dataset_path: str) -> None:
    """Test the compute mean and std function"""

    mean_and_std = ModelInterface.compute_mean_and_std(dirpath=dataset_path)

    assert np.isclose(mean_and_std["mean"][0], 0.47488933801651, atol=1e-9)
    assert np.isclose(mean_and_std["mean"][1], 0.4632834792137146, atol=1e-9)
    assert np.isclose(mean_and_std["mean"][2], 0.4371258318424225, atol=1e-9)

    assert np.isclose(mean_and_std["std"][0], 0.21972933411598206, atol=1e-9)
    assert np.isclose(mean_and_std["std"][1], 0.22210058569908142, atol=1e-9)
    assert np.isclose(mean_and_std["std"][2], 0.22161932289600372, atol=1e-9)


def test_compute_mean_and_std_detection() -> None:
    """Test compute mean and std on the COCO detection dataset."""

    det_dataset_path = f"{os.path.dirname(os.path.dirname(__file__))}/test_detection_dataset"
    mean_and_std = ModelInterface.compute_mean_and_std(dirpath=det_dataset_path)

    assert len(mean_and_std["mean"]) == 3
    assert len(mean_and_std["std"]) == 3
    assert all(0.0 < m < 1.0 for m in mean_and_std["mean"])
    assert all(0.0 < s < 1.0 for s in mean_and_std["std"])
