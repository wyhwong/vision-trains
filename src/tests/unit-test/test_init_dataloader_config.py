from vision_trains.data_structures.configs import DataloaderConfig


def test_init_dataloader_config() -> None:
    """Test DataloaderConfig initialization"""

    c = DataloaderConfig(batch_size=32, num_workers=4)

    assert c
