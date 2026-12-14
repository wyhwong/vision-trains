from pydantic import BaseModel, ConfigDict


class BaseDataModel(BaseModel):
    """Base Pydantic model for all structured configurations and schemas in vision_trains."""


class BaseRuntimeModel(BaseModel):
    """Base Pydantic model for runtime payloads that hold non-JSON objects such as NumPy arrays."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
