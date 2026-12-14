from pydantic import NonNegativeInt, PositiveInt

from vision_trains.data_structures.base import BaseDataModel


class DataloaderConfig(BaseDataModel):
    """Dataset loader configuration."""

    batch_size: PositiveInt
    num_workers: NonNegativeInt = 0
    use_weighted_sampler: bool = False
    ignore_dataset_mapping: bool = False
