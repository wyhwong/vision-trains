# Real-Time Deployment Overview

`vision-trains` includes an optional lightweight real-time inference engine (`deploy` and `deploy-headless`) supporting **single-stage** and **two-stage** models over local cameras, RTSP/HTTP video streams, video files, and image directories — with native OpenCV rendering, `--stream-to-browser` MJPEG streaming, persistent object tracking, and optional FastAPI JSON endpoints.

---

## Optional Installation

Deployment dependencies (`opencv-python`, `fastapi`, `uvicorn`) live in the optional **`inference`** group so training-only environments stay minimal:

=== "uv (Recommended)"

    ```bash
    uv add "vision-trains[inference]"

    # Or inside this repository
    cd src && uv sync --extra inference
    ```

=== "pip"

    ```bash
    pip3 install "vision-trains[inference]"
    ```

---

## How Inference Works Across the 4 Deployment Modes

Configure either **both** `detector` and `classifier` (`two_stage`), or only one (`detector_only` or `classifier_only`):

| Deployment Mode | Configured Models | Cropping? | Final Class Label (`label`) | Dedicated Guide |
| --- | --- | --- | --- | --- |
| **1. Detector Only (Class-Mapped)** | `detector` (`num_classes: N`) | No | Detector's class label (`det_label`) | [Detector Only (Class-Mapped)](detector-with-classes.md) |
| **2. Detector Only (Object-Only)** | `detector` (`num_classes: 1`, `ignore_dataset_mapping: true`) | No | `"object"` (`detector_labels: {0: "object"}`) | [Detector Only (Object-Only)](detector-object-only.md) |
| **3. Detector + Classifier (Two-Stage)** | `detector` + `classifier` | **Yes** — crops each detected ROI from the full image & resizes | **Classifier label (`cls_label`) overrides detector label** | [Detector + Classifier (Two-Stage)](detector-and-classifier.md) |
| **4. Classifier Only (Full-Image)** | `classifier` only | **No** — classifies the full image directly | Classifier label (`cls_label`) | [Classifier Only (Full-Image)](classifier-only.md) |

```mermaid
flowchart LR
    A["Camera(s) / RTSP URL(s) /\nVideo File / Image Dir"] --> B["VideoStreamReader /\nImageDirectoryStreamReader"]
    B --> C["Optional Frame Filters\n(Built-In or @register_filter)"]
    C --> D{"Deployment Mode"}
    D -->|"two_stage"| E1["Detector -> Crop ROIs -> Resize -> Classifier\n(Final label = cls_label, overriding det_label)"]
    D -->|"detector_only"| E2["Detector Only\n(Final label = det_label or 'object')"]
    D -->|"classifier_only"| E3["Classifier on Full Image (No Cropping)\n(Final label = cls_label)"]
    E1 --> F["LightweightObjectTracker\n(Per-Source track_id + duration)"]
    E2 --> F
    E3 --> F
    F --> G1["deploy (default):\nNative OpenCV Window / Grid"]
    F --> G2["deploy --stream-to-browser:\nBrowser MJPEG UI (/, /video_feed)"]
    F --> G3["deploy-headless:\nStdout JSON Lines / FastAPI Worker"]
    F -. "--with-fastapi-endpoint" .-> G4["FastAPI JSON API\n/api/v1/inference & /sources"]
```

---

## Launching Live Viewers & Headless Workers

### Native OpenCV Window vs. Browser Stream (`deploy`)

By default, `deploy` renders raw BGR frames directly in a lightweight native OpenCV window (no JPEG encoding, no FastAPI server unless `--with-fastapi-endpoint` is set). Pass `--stream-to-browser` to serve an interactive MJPEG browser viewer at `http://<host>:<port>/`:

```bash
# 1. Native OpenCV window (default)
vision-trains deploy -c inference.yml --source 0

# 2. Browser MJPEG viewer (http://127.0.0.1:8000/)
vision-trains deploy -c inference.yml --source 0 --stream-to-browser --port 8000

# 3. Browser stream + FastAPI JSON query endpoints (/api/v1/inference)
vision-trains deploy --preset deploy_realtime_fast --source 0 --stream-to-browser --with-fastapi-endpoint

# 4. Online RTSP stream with grayscale filter enabled at startup
vision-trains deploy -c inference.yml -s rtsp://camera-host:554/stream -f grayscale

# 5. Multi-source tiled grid across two cameras or video files
vision-trains deploy --preset deploy_detector_only -s 0 -s rtsp://camera-2/stream
```

### Headless Mode (`deploy-headless`)

Runs without any GUI window — ideal for servers, SSH sessions, and edge containers:

```bash
# Headless JSON-only FastAPI server backed by a continuous tracking worker
vision-trains deploy-headless -c inference.yml --source 0 --port 8000 --with-fastapi-endpoint

# Direct headless loop printing tracked JSON snapshots to stdout
vision-trains deploy-headless --preset deploy_realtime_fast --source ./images --max-frames 50
```

See **[FastAPI Endpoints & Filters](api-and-filters.md)** for interactive OpenCV hotkeys, real-time frame filters, REST routes, and JSON schemas.
