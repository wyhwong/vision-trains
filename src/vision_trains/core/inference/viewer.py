import math
import time
from typing import Any

import numpy as np

from vision_trains.constants import FILTER_KEYBINDINGS
from vision_trains.core.inference._deps import require_cv2
from vision_trains.data_structures.configs import InferenceConfig
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)

_HUD_KEYS_LINE = (
    "[g]ray [b]lur [e]dge [s]harp [i]nv [p]sepia [c]lahe [m]irror | [o]verlay [f]ilter->model [r]eset [h]ud [q]uit"
)


def render_status_frame(message: str, width: int = 640, height: int = 400) -> np.ndarray:
    """Create a dark placeholder BGR frame with a centered status message."""

    cv2 = require_cv2()
    frame = np.full((height, width, 3), 20, dtype=np.uint8)
    (text_w, text_h), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    x = max(16, (width - text_w) // 2)
    y = (height + text_h) // 2
    cv2.putText(frame, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 210, 225), 2, cv2.LINE_AA)
    return frame


def draw_viewer_hud(
    frame_bgr: np.ndarray,
    fps: float,
    latency_ms: float,
    num_detections: int,
    settings: dict[str, Any],
) -> np.ndarray:
    """Render a lightweight translucent HUD bar at the top of the OpenCV window."""

    cv2 = require_cv2()
    canvas = frame_bgr.copy()
    bar_h = min(52, canvas.shape[0])

    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (canvas.shape[1], bar_h), (18, 20, 28), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)

    active = settings.get("active_filters", [])
    filters_str = ",".join(active) if active else "none"
    target = "model+view" if settings.get("apply_filters_to_model") else "view"
    status_line = (
        f"FPS: {fps:.1f} | {latency_ms:.1f}ms | Objects: {num_detections} | " f"Filters ({target}): {filters_str}"
    )

    cv2.putText(canvas, status_line, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 250), 1, cv2.LINE_AA)
    if bar_h >= 42:
        cv2.putText(canvas, _HUD_KEYS_LINE, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (165, 178, 200), 1, cv2.LINE_AA)
    return canvas


def handle_viewer_key(key_code: int, runtime: Any, show_hud: bool) -> tuple[bool, bool]:
    """Process a single OpenCV ``waitKey`` press and update runtime filters or display toggles.

    Args:
        key_code (int): Masked ASCII key code (``cv2.waitKey(1) & 0xFF``).
        runtime (Any): Active ``InferenceRuntime`` instance.
        show_hud (bool): Current HUD visibility state.

    Returns:
        tuple[bool, bool]: ``(should_continue, updated_show_hud)``.
    """

    if key_code in (255, -1):
        return True, show_hud

    if key_code == 27:  # ESC
        return False, show_hud

    char = chr(key_code).lower()
    if char == "q":
        return False, show_hud

    if char == "h":
        return True, not show_hud

    settings = runtime.pipeline.get_settings()
    if char in FILTER_KEYBINDINGS:
        target_filter = FILTER_KEYBINDINGS[char].value
        active = list(settings["active_filters"])
        if target_filter in active:
            active.remove(target_filter)
        else:
            active.append(target_filter)
        runtime.pipeline.update_settings(active_filters=active)
    elif char == "r":
        runtime.pipeline.update_settings(active_filters=[])
    elif char == "o":
        runtime.pipeline.update_settings(show_overlays=not settings["show_overlays"])
    elif char == "f":
        runtime.pipeline.update_settings(apply_filters_to_model=not settings["apply_filters_to_model"])

    return True, show_hud


def _window_is_closed(cv2: Any, window_name: str) -> bool:
    """Return True if the user clicked the native window close button."""

    try:
        return bool(cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1)
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def compose_multi_source_grid(
    frames_by_source: dict[str, np.ndarray],
    tile_size: tuple[int, int] = (480, 320),
) -> np.ndarray:
    """Arrange multiple annotated BGR frames into a labeled tiled grid for the OpenCV viewer."""

    cv2 = require_cv2()
    if len(frames_by_source) == 1:
        return next(iter(frames_by_source.values()))

    tile_w, tile_h = tile_size
    tiles: list[np.ndarray] = []
    for label, frame in frames_by_source.items():
        resized = cv2.resize(frame, (tile_w, tile_h))
        cv2.rectangle(resized, (0, tile_h - 24), (tile_w, tile_h), (18, 20, 28), -1)
        cv2.putText(resized, label, (8, tile_h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 236, 248), 1, cv2.LINE_AA)
        tiles.append(resized)

    cols = math.ceil(math.sqrt(len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    blank = np.full((tile_h, tile_w, 3), 20, dtype=np.uint8)
    while len(tiles) < rows * cols:
        tiles.append(blank.copy())

    row_strips = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(rows)]
    return np.vstack(row_strips)


def _apply_hud_if_enabled(
    display: np.ndarray,
    runtime: Any,
    latency_ms: float,
    num_detections: int,
    show_hud: bool,
) -> np.ndarray:
    """Overlay the viewer HUD bar on ``display`` when ``show_hud`` is enabled."""

    if not show_hud:
        return display
    state = runtime.get_state_dict()
    return draw_viewer_hud(
        frame_bgr=display,
        fps=state["fps"],
        latency_ms=latency_ms,
        num_detections=num_detections,
        settings=state["settings"],
    )


def _render_next_viewer_frame(runtime: Any, show_hud: bool) -> tuple[np.ndarray | None, bool]:
    """Step the runtime and return ``(display_frame, result_available)``.

    Returns ``(None, False)`` when all finite media sources are exhausted.
    """

    if getattr(runtime, "is_multi_source", False):
        step_results = runtime.step_all_sources()
        if not step_results:
            if getattr(runtime, "all_exhausted", False):
                return None, False
            return render_status_frame(f"Waiting for sources: {list(runtime.streams)}"), False

        frames_map = {k: r.annotated_frame for k, r in step_results.items()}
        display = compose_multi_source_grid(frames_map)
        total_dets = sum(len(r.detections) for r in step_results.values())
        avg_latency = sum(r.latency_ms for r in step_results.values()) / len(step_results)
        return _apply_hud_if_enabled(display, runtime, avg_latency, total_dets, show_hud), True

    result = runtime.step_headless()
    if result is None:
        if getattr(runtime, "all_exhausted", False):
            return None, False
        msg = runtime.stream.error or f"Waiting for video source: {runtime.stream.source}"
        return render_status_frame(msg), False

    display = _apply_hud_if_enabled(
        result.annotated_frame, runtime, result.latency_ms, len(result.detections), show_hud
    )
    return display, True


def _throttle_loop(start_time: float, result_available: bool, min_interval: float) -> None:
    """Sleep briefly when waiting for frames or enforcing ``max_fps``."""

    if not result_available:
        time.sleep(0.03)
    elif min_interval > 0.0:
        remaining = min_interval - (time.perf_counter() - start_time)
        if remaining > 0.0:
            time.sleep(remaining)


def run_opencv_viewer(
    runtime: Any,
    inference_config: InferenceConfig,
    max_frames: int | None = None,
) -> int:
    """Display one or more live annotated video streams in a native OpenCV window on the main thread.

    Args:
        runtime (Any): Active ``InferenceRuntime`` instance.
        inference_config (InferenceConfig): Deployment configuration.
        max_frames (int | None): Optional maximum number of frames to render before exiting.

    Returns:
        int: Number of processed frames rendered.
    """

    cv2 = require_cv2()
    window_name = inference_config.window_name
    show_hud = inference_config.show_hud
    min_interval = 1.0 / inference_config.max_fps if inference_config.max_fps else 0.0
    rendered_frames = 0

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    local_logger.info("Opened native video window '%s'. Press 'q' or ESC to exit.", window_name)

    try:
        while max_frames is None or rendered_frames < max_frames:
            t0 = time.perf_counter()
            display, result_available = _render_next_viewer_frame(runtime=runtime, show_hud=show_hud)
            if display is None:
                break
            if result_available:
                rendered_frames += 1

            cv2.imshow(window_name, display)
            key = cv2.waitKey(1) & 0xFF
            should_continue, show_hud = handle_viewer_key(key, runtime=runtime, show_hud=show_hud)
            if not should_continue or _window_is_closed(cv2, window_name):
                break

            _throttle_loop(start_time=t0, result_available=result_available, min_interval=min_interval)
    except KeyboardInterrupt:
        local_logger.info("Native video viewer interrupted by user.")
    finally:
        cv2.destroyAllWindows()

    return rendered_frames
