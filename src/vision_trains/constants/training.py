COCO_IOU_THRESHOLDS: tuple[float, ...] = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]

DEFAULT_RANDOM_SEED: int = 42
DEFAULT_PRECISION: int = 32
DEFAULT_VALIDATE_EVERY: int = 1
DEFAULT_SAVE_EVERY: int = 3
DEFAULT_PATIENCE: int = 5
