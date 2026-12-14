from typing import Callable, Literal

import numpy as np
import torch

PrecisionType = Literal[64, 32, 16, "64-true", "32-true", "16-mixed", "bf16-mixed"]
DetectionBatch = tuple[list[torch.Tensor], list[dict[str, torch.Tensor]]]
FilterFn = Callable[[np.ndarray], np.ndarray]
