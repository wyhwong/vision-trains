from pydantic import PositiveInt, field_validator

from vision_trains import constants as C
from vision_trains.data_structures.base import BaseDataModel
from vision_trains.data_structures.configs.model import ModelConfig


class ExportConfig(BaseDataModel):
    """Configuration for exporting a trained or initialized model to ONNX, torch.export, or quantized weights."""

    model: ModelConfig
    output_path: str
    export_format: C.ExportFormat = C.ExportFormat.ONNX
    input_height: PositiveInt = 224
    input_width: PositiveInt = 224
    batch_size: PositiveInt = 1
    opset_version: PositiveInt = 18
    dynamic_batch: bool = True
    half: bool = False
    device: str = "cpu"
    image_mean: list[float] | None = None
    image_std: list[float] | None = None

    @field_validator("output_path")
    @classmethod
    def output_path_is_valid(cls, v: str) -> str:
        """Ensure output_path is a non-empty file path."""

        cleaned = v.strip()
        if not cleaned:
            raise ValueError("output_path must be a non-empty file path.")
        return cleaned


class ExportResult(BaseDataModel):
    """Structured metadata returned after exporting a model artifact."""

    output_path: str
    export_format: C.ExportFormat
    backbone: str
    is_detector: bool
    input_shape: list[int]
    file_size_bytes: int
    validated: bool = False
