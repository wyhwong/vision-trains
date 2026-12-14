import numpy as np

from vision_trains.constants.enum import FilterType

BOX_PALETTE: tuple[tuple[int, int, int], ...] = (
    (66, 133, 244),
    (52, 168, 83),
    (251, 188, 5),
    (234, 67, 53),
    (171, 71, 188),
    (0, 172, 193),
    (255, 112, 67),
)

SHARPEN_KERNEL = np.array([[0.0, -1.0, 0.0], [-1.0, 5.0, -1.0], [0.0, -1.0, 0.0]], dtype=np.float32)

SEPIA_MATRIX = np.array(
    [
        [0.131, 0.534, 0.272],
        [0.168, 0.686, 0.349],
        [0.189, 0.769, 0.393],
    ],
    dtype=np.float32,
)

FILTER_KEYBINDINGS: dict[str, FilterType] = {
    "g": FilterType.GRAYSCALE,
    "b": FilterType.GAUSSIAN_BLUR,
    "e": FilterType.EDGE_DETECTION,
    "s": FilterType.SHARPEN,
    "i": FilterType.INVERT,
    "p": FilterType.SEPIA,
    "c": FilterType.CLAHE,
    "m": FilterType.MIRROR,
}

DEFAULT_SCORE_THRESHOLD: float = 0.5
DEFAULT_IOU_THRESHOLD: float = 0.5
DEFAULT_TRACKER_IOU_THRESHOLD: float = 0.3
DEFAULT_TRACKER_MAX_MISSED_FRAMES: int = 15
DEFAULT_SERVER_HOST: str = "127.0.0.1"
DEFAULT_SERVER_PORT: int = 8000
DEFAULT_WINDOW_NAME: str = "vision-trains"
STALE_RESULT_SECONDS: float = 0.5
