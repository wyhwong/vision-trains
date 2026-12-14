from typing import Any

INSTALL_HINT = (
    "Inference dependencies are not installed. "
    "Install them with `pip install 'vision-trains[inference]'` "
    "or `uv sync --extra inference` (or `uv sync --group inference`)."
)


def require_cv2() -> Any:
    """Lazily import OpenCV or raise a helpful ImportError."""

    try:
        import cv2  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError(f"Missing dependency `opencv-python`. {INSTALL_HINT}") from exc
    return cv2


def require_fastapi() -> tuple[Any, Any, Any]:
    """Lazily import FastAPI components or raise a helpful ImportError."""

    try:
        from fastapi import APIRouter, FastAPI, HTTPException  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError(f"Missing dependency `fastapi`. {INSTALL_HINT}") from exc
    return FastAPI, APIRouter, HTTPException


def require_uvicorn() -> Any:
    """Lazily import uvicorn or raise a helpful ImportError."""

    try:
        import uvicorn  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        raise ImportError(f"Missing dependency `uvicorn`. {INSTALL_HINT}") from exc
    return uvicorn
