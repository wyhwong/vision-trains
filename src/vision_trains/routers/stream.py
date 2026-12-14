"""FastAPI router serving a lightweight browser video viewer and MJPEG stream for --stream-to-browser."""

import time
from collections.abc import Iterator
from typing import Any

import numpy as np

from vision_trains.core.inference._deps import require_cv2, require_fastapi
from vision_trains.core.inference.viewer import (
    compose_multi_source_grid,
    draw_viewer_hud,
    render_status_frame,
)
from vision_trains.data_structures.configs import InferenceConfig

_BROWSER_VIEWER_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{title}</title>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #11131a; color: #e8ecf4; }}
    header {{ display: flex; align-items: center; justify-content: space-between; padding: 12px 20px; background: #181c27; border-bottom: 1px solid #282e40; }}
    main {{ max-width: 1120px; margin: 20px auto; padding: 0 16px; display: grid; gap: 16px; }}
    .stream-box {{ background: #0b0d12; border: 1px solid #282e40; border-radius: 10px; overflow: hidden; text-align: center; }}
    .stream-box img {{ width: 100%; max-height: 72vh; object-fit: contain; display: block; margin: 0 auto; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; background: #181c27; padding: 12px 16px; border-radius: 10px; border: 1px solid #282e40; }}
    button {{ background: #262d40; color: #e8ecf4; border: 1px solid #3a435c; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }}
    button.active {{ background: #3b82f6; border-color: #60a5fa; color: #fff; }}
    .meta {{ font-size: 13px; color: #9aa6c0; }}
    a {{ color: #60a5fa; text-decoration: none; }}
  </style>
</head>
<body>
  <header>
    <strong>{title}</strong>
    <span class="meta" id="telemetry">Connecting...</span>
  </header>
  <main>
    <div class="stream-box">
      <img id="video-feed" src="/video_feed" alt="Live inference video stream" />
    </div>
    <div class="controls" id="filter-bar"></div>
    <div class="meta">{api_hint}</div>
  </main>
  <script>
    let state = {{ settings: {{ active_filters: [], show_overlays: true, apply_filters_to_model: false }}, available_filters: [] }};
    async function refreshState() {{
      try {{
        const res = await fetch('/api/state');
        if (!res.ok) return;
        state = await res.json();
        document.getElementById('telemetry').textContent =
          `FPS: ${{state.fps}} | Latency: ${{state.latency_ms}} ms | Objects: ${{state.detections.length}} | Source: ${{state.source}}`;
        renderControls();
      }} catch (e) {{}}
    }}
    async function updateSettings(patch) {{
      await fetch('/api/settings', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify(patch),
      }});
      await refreshState();
    }}
    function renderControls() {{
      const bar = document.getElementById('filter-bar');
      bar.innerHTML = '';
      const active = new Set(state.settings.active_filters || []);
      for (const name of (state.available_filters || [])) {{
        const btn = document.createElement('button');
        btn.textContent = name;
        if (active.has(name)) btn.classList.add('active');
        btn.onclick = () => {{
          const next = new Set(active);
          if (next.has(name)) next.delete(name); else next.add(name);
          updateSettings({{ active_filters: Array.from(next) }});
        }};
        bar.appendChild(btn);
      }}
      const ovBtn = document.createElement('button');
      ovBtn.textContent = state.settings.show_overlays ? 'Overlays: ON' : 'Overlays: OFF';
      if (state.settings.show_overlays) ovBtn.classList.add('active');
      ovBtn.onclick = () => updateSettings({{ show_overlays: !state.settings.show_overlays }});
      bar.appendChild(ovBtn);

      const rstBtn = document.createElement('button');
      rstBtn.textContent = 'Reset Filters';
      rstBtn.onclick = () => updateSettings({{ active_filters: [] }});
      bar.appendChild(rstBtn);
    }}
    refreshState();
    setInterval(refreshState, 1000);
  </script>
</body>
</html>
"""


def encode_frame_jpeg(frame_bgr: np.ndarray, quality: int = 80) -> bytes:
    """Encode a BGR uint8 frame into JPEG bytes."""

    cv2 = require_cv2()
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode frame for browser streaming.")
    return bytes(encoded.tobytes())


def get_browser_display_frame(runtime: Any, show_hud: bool = True) -> np.ndarray:
    """Return the latest annotated frame (or multi-source grid / waiting placeholder) for MJPEG streaming."""

    if getattr(runtime, "is_multi_source", False):
        frames_map: dict[str, np.ndarray] = {}
        total_dets = 0
        latencies: list[float] = []
        for key in runtime.streams:
            res = runtime.get_current_result(fresh=False, source_id=key)
            if res is not None:
                frames_map[key] = res.annotated_frame
                total_dets += len(res.detections)
                latencies.append(res.latency_ms)

        if not frames_map:
            return render_status_frame(f"Waiting for sources: {list(runtime.streams)}")

        display = compose_multi_source_grid(frames_map)
        avg_latency = sum(latencies) / len(latencies)
    else:
        res = runtime.get_current_result(fresh=False)
        if res is None:
            msg = runtime.stream.error or f"Waiting for video source: {runtime.stream.source}"
            return render_status_frame(msg)
        display = res.annotated_frame
        total_dets = len(res.detections)
        avg_latency = res.latency_ms

    if not show_hud:
        return display

    state = runtime.get_state_dict()
    return draw_viewer_hud(
        frame_bgr=display,
        fps=state["fps"],
        latency_ms=avg_latency,
        num_detections=total_dets,
        settings=state["settings"],
    )


def _mjpeg_frame_generator(
    runtime: Any,
    inference_config: InferenceConfig,
    max_frames: int | None = None,
) -> Iterator[bytes]:
    """Yield multipart/x-mixed-replace JPEG frames for browser streaming."""

    min_interval = 1.0 / inference_config.max_fps if inference_config.max_fps else 0.03
    sent = 0
    while max_frames is None or sent < max_frames:
        t0 = time.perf_counter()
        frame = get_browser_display_frame(runtime=runtime, show_hud=inference_config.show_hud)
        jpg = encode_frame_jpeg(frame, quality=inference_config.jpeg_quality)
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        sent += 1

        if max_frames is not None and sent >= max_frames:
            break
        remaining = min_interval - (time.perf_counter() - t0)
        if remaining > 0.0:
            time.sleep(remaining)


def create_stream_router(runtime: Any, inference_config: InferenceConfig) -> Any:
    """Create the FastAPI APIRouter serving the browser HTML viewer (``/``) and MJPEG stream (``/video_feed``)."""

    _, APIRouter, _ = require_fastapi()
    from fastapi.responses import HTMLResponse, StreamingResponse  # pylint: disable=import-outside-toplevel

    router = APIRouter(tags=["Browser Stream"])

    @router.get("/", response_class=HTMLResponse)
    def viewer_page() -> str:
        api_hint = (
            'JSON query endpoints active: <a href="/api/v1/inference">/api/v1/inference</a> | '
            '<a href="/api/v1/inference/sources">/api/v1/inference/sources</a>'
            if inference_config.enable_query_endpoints
            else "Live browser stream mode (pass --with-fastapi-endpoint to also enable /api/v1/inference)."
        )
        return _BROWSER_VIEWER_HTML.format(title=inference_config.window_name, api_hint=api_hint)

    @router.get("/video_feed")
    def video_feed(max_frames: int | None = None) -> Any:
        return StreamingResponse(
            _mjpeg_frame_generator(runtime=runtime, inference_config=inference_config, max_frames=max_frames),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return router
