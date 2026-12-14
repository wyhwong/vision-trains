import os

from pydantic import PositiveInt, field_validator

from vision_trains import constants as C
from vision_trains import registry
from vision_trains.data_structures.base import BaseDataModel


class ModelConfig(BaseDataModel):
    """Model configuration."""

    backbone: C.ModelBackbone | str
    num_classes: PositiveInt
    weights: str | None = "DEFAULT"
    checkpoint_path: str | None = None

    @field_validator("backbone")
    @classmethod
    def backbone_is_valid(cls, v: C.ModelBackbone | str) -> C.ModelBackbone | str:
        """Accept built-in ModelBackbone values or custom-registered backbone names."""

        if isinstance(v, C.ModelBackbone):
            return v
        try:
            return C.ModelBackbone(v)
        except ValueError:
            if registry.is_registered_backbone(v):
                return v
            raise ValueError(
                f"Unsupported backbone '{v}'. Use a built-in ModelBackbone or register a custom one "
                "via vision_trains.register_backbone()."
            ) from None

    @field_validator("checkpoint_path")
    @classmethod
    def checkpoint_path_is_valid(cls, v: str | None) -> str | None:
        """Validate the checkpoint path."""

        if v is not None and not v.endswith(".ckpt"):
            raise ValueError("checkpoint_path must be a .ckpt file")

        if v is not None and not os.path.isfile(v):
            raise ValueError("checkpoint_path must be a valid file")

        return v
