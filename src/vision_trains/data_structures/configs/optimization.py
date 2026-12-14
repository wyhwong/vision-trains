from typing import Self

from pydantic import NonNegativeFloat, PositiveFloat, PositiveInt, model_validator

from vision_trains import constants as C
from vision_trains.data_structures.base import BaseDataModel


class OptimizerConfig(BaseDataModel):
    """Optimizer configuration."""

    name: C.OptimizerType
    lr: PositiveFloat
    weight_decay: NonNegativeFloat = 0.0
    momentum: NonNegativeFloat | None = None
    alpha: NonNegativeFloat | None = None
    betas: tuple[NonNegativeFloat, NonNegativeFloat] | None = None

    @model_validator(mode="after")
    def validate_adam(self) -> Self:
        """Validate the Adam optimizer configuration."""

        if self.name is C.OptimizerType.ADAM:
            if self.momentum:
                raise ValueError("momentum is expected to be None for Adam optimizer")

            if self.alpha:
                raise ValueError("alpha is expected to be None for Adam optimizer")

        return self

    @model_validator(mode="after")
    def validate_adamw(self) -> Self:
        """Validate the AdamW optimizer configuration."""

        if self.name is C.OptimizerType.ADAMW:
            if self.momentum:
                raise ValueError("momentum is expected to be None for AdamW optimizer")

            if self.alpha:
                raise ValueError("alpha is expected to be None for AdamW optimizer")

        return self

    @model_validator(mode="after")
    def validate_sgd(self) -> Self:
        """Validate the SGD optimizer configuration."""

        if self.name is C.OptimizerType.SGD:
            if self.alpha:
                raise ValueError("alpha is expected to be None for SGD optimizer")

            if self.betas:
                raise ValueError("betas is expected to be None for SGD optimizer")

        return self

    @model_validator(mode="after")
    def validate_rmsprop(self) -> Self:
        """Validate the RMSprop optimizer configuration."""

        if self.name is C.OptimizerType.RMSPROP:
            if self.betas:
                raise ValueError("betas is expected to be None for RMSprop optimizer")

        return self


class SchedulerConfig(BaseDataModel):
    """Learning-rate scheduler configuration."""

    name: C.SchedulerType
    lr_min: NonNegativeFloat | None = None
    step_size: PositiveInt | None = None
    gamma: NonNegativeFloat | None = None

    @model_validator(mode="after")
    def validate_step(self) -> Self:
        """Validate the StepLR scheduler configuration."""

        if self.name is C.SchedulerType.STEP:
            if self.lr_min:
                raise ValueError("lr_min is expected to be None for StepLR scheduler")

            if self.gamma is None:
                raise ValueError("gamma is expected to be input for StepLR scheduler")

            if self.step_size is None:
                raise ValueError("step_size is expected to be input for StepLR scheduler")

        return self

    @model_validator(mode="after")
    def validate_cosine(self) -> Self:
        """Validate the CosineAnnealingLR scheduler configuration."""

        if self.name is C.SchedulerType.COSINE:
            if self.lr_min is None:
                raise ValueError("lr_min is expected to be input for CosineAnnealingLR scheduler")

            if self.gamma:
                raise ValueError("gamma is expected to be None for CosineAnnealingLR scheduler")

            if self.step_size:
                raise ValueError("step_size is expected to be None for CosineAnnealingLR scheduler")

        return self
