# Installation

## Requirements

- **Python:** `>= 3.12` (support for Python 3.11 and earlier has been dropped)
- **PyTorch:** `>= 2.15.0`
- **TorchVision:** `>= 0.29.0`
- **Lightning:** `>= 2.6.0`

---

## Install from PyPI

=== "uv (Recommended)"

    ```bash
    uv add vision-trains

    # With optional real-time deployment dependencies (OpenCV, FastAPI, Uvicorn)
    uv add "vision-trains[inference]"
    ```

=== "pip"

    ```bash
    pip3 install vision-trains

    # With optional real-time deployment dependencies
    pip3 install "vision-trains[inference]"
    ```

!!! tip "GPU / CUDA Support"
    On Linux, standard PyPI wheels for PyTorch `>= 2.15` include CUDA 13.2 runtime dependencies automatically. On macOS Apple Silicon, PyTorch ships with MPS acceleration out of the box.

    If you need to point explicitly to the PyTorch CUDA 13.2 wheel index:

    ```bash
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
    ```

---

## Development Setup

Clone the repository and create a locked development environment with `uv`:

```bash
git clone https://github.com/wyhwong/vision-trains.git
cd vision-trains/src
uv sync --all-groups
```

Run the test suite to verify your installation:

```bash
uv run pytest --disable-warnings --cov=vision_trains
```

Build the documentation locally:

```bash
# From the repository root
src/.venv/bin/zensical serve
```
