# CLI Reference

`vision-trains` can be invoked either via its installed console script (`vision-trains`) or as a Python module (`python -m vision_trains`).

---

## Command Overview

| Command | Purpose | Extra Required |
| --- | --- | --- |
| `vision-trains run` | Execute classification or detection training and/or evaluation from YAML | Core |
| `vision-trains deploy` | Live real-time deployment in an OpenCV window or `--stream-to-browser` | `[inference]` |
| `vision-trains deploy-headless` | Headless real-time deployment (stdout JSON lines or JSON-only FastAPI) | `[inference]` |
| `vision-trains export` | Export a checkpoint or model to ONNX, `torch.export`, or dynamic INT8 | Core |
| `vision-trains preset list` | List built-in starter presets by category | Core |
| `vision-trains preset export` | Export a built-in starter preset to YAML | Core |
| `vision-trains compute-mean-and-std` | Compute RGB channel mean & std for `ImageFolder` or COCO datasets | Core |
| `vision-trains get-output-mapping` | Print the class-to-index label mapping for a dataset | Core |
| `vision-trains profile` | Profile a `run` pipeline with `pyinstrument` and save `profile.html` | `dev` |

---

## `run` — Training & Evaluation

```bash
vision-trains run -c config.yml -o ./output
```

| Option | Required | Description |
| --- | --- | --- |
| `-c, --config-path PATH` | Yes | Path to a `PipelineConfig` YAML file. |
| `-o, --output-dir PATH` | Yes | Directory for checkpoints, TensorBoard logs, and diagnostic reports. |

---

## `deploy` & `deploy-headless` — Real-Time Deployment

```bash
# Native OpenCV viewer (default)
vision-trains deploy -c inference.yml --source 0

# Stream annotated MJPEG video to browser + FastAPI JSON query API
vision-trains deploy -c inference.yml --source 0 --stream-to-browser --with-fastapi-endpoint --port 8000

# Headless JSON-only FastAPI server
vision-trains deploy-headless --preset deploy_realtime_fast --source 0 --with-fastapi-endpoint
```

| Option | Commands | Description |
| --- | --- | --- |
| `-c, --config-path PATH` | Both | Path to an `InferenceConfig` YAML file (mutually exclusive with `--preset`). |
| `--preset NAME` | Both | Built-in deployment preset name (e.g., `deploy_realtime_fast`). |
| `-s, --source SRC` *(repeatable)* | Both | Camera index (`0`), RTSP/HTTP URL, video file, or image directory. Pass multiple times for multi-source grids. |
| `--loop-media` | Both | Loop finite video files or image directories at EOF. |
| `--host HOST` / `-p, --port PORT` | Both | Override FastAPI / browser server bind host and port. |
| `-d, --device DEV` | Both | Override inference device (`auto`, `cpu`, `cuda`, `mps`). |
| `--score-threshold FLOAT` | Both | Override detection confidence threshold (`[0, 1]`). |
| `-f, --filter NAME` *(repeatable)* | Both | Enable initial built-in or `@register_filter` frame filters. |
| `--stream-to-browser` | `deploy` only | Stream live MJPEG video & controls to `http://<host>:<port>/` instead of opening an OpenCV window. |
| `--with-fastapi-endpoint` | Both | Mount `/api/v1/inference`, `/api/v1/inference/sources`, and `/api/v1/inference/tracks`. |
| `--max-frames INT` | Both | Stop cleanly after processing `N` frames. |

---

## `export` — Export Trained Models

```bash
vision-trains export -c pipeline.yml --checkpoint best.ckpt --format onnx -o model.onnx
vision-trains export -b mobilenet_v3_small -n 7 --checkpoint best.ckpt --format torch_export --height 128 --width 128 -o model.pt2
```

| Option | Default | Description |
| --- | --- | --- |
| `-c, --config-path PATH` | `None` | Optional pipeline YAML providing backbone, class count, resize dimensions, and mean/std. |
| `-b, --backbone NAME` | `None` | Built-in or custom-registered backbone name (required if `-c` omitted). |
| `-n, --num-classes INT` | `None` | Number of foreground classes (required if `-c` omitted). |
| `--checkpoint / --checkpoint-path PATH` | `None` | Path to a trained `.ckpt` file. |
| `--weights TAG` | `None` | Optional TorchVision pretrained weights tag. |
| `--format FMT` | `onnx` | `onnx`, `torch_export`, or `quantized_dynamic`. |
| `-o, --output-path PATH` | *Required* | Destination artifact path (`.onnx`, `.pt2`, or `.pt`). |
| `--height INT` / `--width INT` | `224` / config | Dummy input tensor spatial dimensions. |
| `--batch-size INT` / `--opset INT` | `1` / `18` | Export batch size and ONNX opset version. |
| `--dynamic-batch / --no-dynamic-batch` | `True` | Enable dynamic batch axis for ONNX classification exports. |
| `--half` | `False` | Cast model and dummy input tensor to FP16 before export. |
| `-d, --device DEV` | `cpu` | Target export device (`cpu`, `cuda`, `mps`). |

---

## `preset` — Starter Presets

```bash
vision-trains preset list [--category classification|detection|deployment]
vision-trains preset export --name detection_fast_mobilenet --output-path pipeline.yml
```

---

## Dataset Helpers

```bash
# Compute RGB channel mean & std (supports ImageFolder and COCO detection directories)
vision-trains compute-mean-and-std --dir-path ./dataset/train

# Print class-to-index label mapping
vision-trains get-output-mapping --dir-path ./dataset/train
```

---

## `profile` — Pipeline Profiling

```bash
vision-trains profile -c config.yml -o ./output --interval 0.001 --timeline [--show-all]
```
