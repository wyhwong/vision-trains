# FastAPI Endpoints, Hotkeys & Filters

This page documents real-time interactive controls (native OpenCV hotkeys and browser filter toggles), custom frame filters, and the optional FastAPI JSON query API.

---

## Interactive Filter Hotkeys (Native OpenCV Window)

Press any key while the `vision-trains deploy` OpenCV window is focused to toggle filters and overlays in real time:

| Key | Action |
| --- | --- |
| `g` | Toggle **Grayscale** filter |
| `b` | Toggle **Gaussian Blur** filter |
| `e` | Toggle **Canny Edge Detection** filter |
| `s` | Toggle **Sharpen** filter |
| `i` | Toggle **Invert** filter |
| `p` | Toggle **Sepia** filter |
| `c` | Toggle **CLAHE** adaptive contrast enhancement |
| `m` | Toggle **Mirror** horizontal flip |
| `o` | Toggle bounding-box & label overlays |
| `f` | Toggle applying filters to model input vs. display only |
| `r` | Reset all active filters |
| `h` | Toggle the on-frame HUD status bar |
| `q` / `ESC` | Exit cleanly |

Custom frame filters can also be registered via `@vision_trains.register_filter("my_filter")` and toggled via `-f my_filter`, browser UI buttons, or `POST /api/settings` — see the [Plugin Registry Guide](../plugin-registry.md).

---

## FastAPI Endpoints

Pass `--with-fastapi-endpoint` (or set `enable_query_endpoints: true` in `inference.yml`) to expose JSON query endpoints (isolated under `vision_trains/routers/`). In `deploy`, FastAPI runs on a background thread sharing the live tracker with the OpenCV viewer; in `deploy-headless`, FastAPI runs with a headless background worker.

| Method & Path | Description |
| --- | --- |
| `GET /` | Live browser viewer UI (enabled when `--stream-to-browser` is passed) |
| `GET /video_feed` | Multipart MJPEG video stream (enabled when `--stream-to-browser` is passed) |
| `GET /health` | Health status, active source, and deployment mode (`headless`, `stream_to_browser`) |
| `GET /api/state` | Live telemetry (`fps`, `latency_ms`, `settings`, `available_filters`, `detections`) |
| `POST /api/settings` | Dynamically update `active_filters`, `score_threshold`, `apply_filters_to_model`, `show_overlays` |
| `POST /api/source` | Switch camera index or online stream URL at runtime |
| `GET /api/v1/inference` | Current tracked snapshot (`?fresh=true`, `?source=<source_id>`) |
| `GET /api/v1/inference/sources` | Aggregated snapshots across all active sources in multi-source mode |
| `GET /api/v1/inference/tracks` | Filter active tracked objects by `?min_duration=2.0`, `?label=tabby`, `?det_label=object`, `?cls_label=tabby`, `?source=<id>` |
| `GET /api/v1/inference/tracks/{track_id}` | Query a specific tracked object by its persistent `track_id` |

---

## Response Schema (`GET /api/v1/inference`)

When a classifier is configured alongside a detector (`two_stage`), `label` and `score` reflect the **classifier prediction** (overriding `det_label`), while both stage outputs remain available for traceability:

```json
{
  "camera_source": 0,
  "timestamp": "2026-12-14T01:35:12.418290Z",
  "latency_ms": 18.42,
  "num_detections": 1,
  "results": [
    {
      "track_id": 1,
      "bbox": [12, 16, 60, 64],
      "label": "tabby",
      "score": 0.8841,
      "det_class_id": 1,
      "det_label": "object",
      "det_score": 0.9312,
      "cls_class_id": 0,
      "cls_label": "tabby",
      "cls_score": 0.8841,
      "first_seen_at": "2026-12-14T01:35:08.102000Z",
      "last_seen_at": "2026-12-14T01:35:12.418290Z",
      "duration_seconds": 4.316,
      "frames_seen": 64
    }
  ]
}
```

To embed these routers inside your own FastAPI service, see the [Python API Reference](../../reference/python-api.md).
