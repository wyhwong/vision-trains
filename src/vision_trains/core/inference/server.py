import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

from vision_trains import constants
from vision_trains.core.inference._deps import require_uvicorn
from vision_trains.core.inference.filters import available_filters
from vision_trains.core.inference.pipeline import InferencePipeline
from vision_trains.core.inference.stream import create_stream_reader
from vision_trains.core.inference.tracker import LightweightObjectTracker
from vision_trains.core.inference.viewer import run_opencv_viewer
from vision_trains.data_structures import InferenceQueryResponse, InferenceResult, MultiSourceQueryResponse
from vision_trains.data_structures.configs import InferenceConfig
from vision_trains.utils import logger

local_logger = logger.get_logger(__name__)


def _source_key(source: int | str, index: int, total: int) -> str:
    """Create a stable string key for a source inside a multi-source runtime."""

    raw = str(source)
    return raw if total == 1 else f"source_{index}:{raw}"


class InferenceRuntime:
    """Shared runtime state coordinating one or more media streams and InferencePipeline."""

    def __init__(
        self,
        inference_config: InferenceConfig,
        pipeline: InferencePipeline | None = None,
        stream_reader: Any | None = None,
        stream_readers: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the runtime state."""

        self._config = inference_config
        self._pipeline = pipeline or InferencePipeline(inference_config=inference_config)
        self._lock = threading.Lock()

        self._streams: dict[str, Any] = {}
        self._trackers: dict[str, LightweightObjectTracker] = {}
        self._last_results: dict[str, InferenceResult | None] = {}
        self._last_ticks: dict[str, float | None] = {}
        self._fps_map: dict[str, float] = {}

        if stream_readers is not None:
            if not stream_readers:
                raise ValueError("stream_readers must not be empty.")
            self._owns_streams = False
            for key, reader in stream_readers.items():
                self._streams[key] = reader
        elif stream_reader is not None:
            self._owns_streams = False
            key = str(getattr(stream_reader, "source", inference_config.source))
            self._streams[key] = stream_reader
        else:
            self._owns_streams = True
            configured = inference_config.resolved_sources
            for idx, src in enumerate(configured):
                key = _source_key(src, idx, len(configured))
                self._streams[key] = create_stream_reader(source=src, loop_media=inference_config.loop_media)

        for idx, key in enumerate(self._streams):
            self._trackers[key] = (
                self._pipeline._tracker  # pylint: disable=protected-access
                if (idx == 0 and len(self._streams) == 1)
                else self._pipeline.create_tracker()
            )
            self._last_results[key] = None
            self._last_ticks[key] = None
            self._fps_map[key] = 0.0

        self._primary_key = next(iter(self._streams))
        self._worker_stop = threading.Event()
        self._worker_thread: threading.Thread | None = None

    @property
    def pipeline(self) -> InferencePipeline:
        """Return the underlying inference pipeline."""

        return self._pipeline

    @property
    def stream(self) -> Any:
        """Return the primary stream reader."""

        return self._streams[self._primary_key]

    @property
    def streams(self) -> dict[str, Any]:
        """Return all managed stream readers keyed by source ID."""

        return dict(self._streams)

    @property
    def is_multi_source(self) -> bool:
        """Return True when more than one media source is configured."""

        return len(self._streams) > 1

    @property
    def all_exhausted(self) -> bool:
        """Return True when every managed stream has finished (e.g. finite video files / image dirs)."""

        return all(bool(getattr(reader, "exhausted", False)) for reader in self._streams.values())

    def _resolve_source_key(self, source_id: str | None) -> str:
        """Resolve an explicit source key or raw source string, defaulting to primary."""

        if source_id is None:
            return self._primary_key
        if source_id in self._streams:
            return source_id
        for key, reader in self._streams.items():
            if str(reader.source) == str(source_id):
                return key
        raise KeyError(f"Unknown source '{source_id}'. Active sources: {list(self._streams)}")

    def start(self, run_background_worker: bool = False) -> None:
        """Start all media streams and optionally a headless background inference worker."""

        if self._owns_streams:
            for reader in self._streams.values():
                reader.start()
        if run_background_worker and (self._worker_thread is None or not self._worker_thread.is_alive()):
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(
                target=self._background_inference_loop,
                name="HeadlessInferenceWorker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        """Stop any background inference worker and all managed streams."""

        self._worker_stop.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None
        if self._owns_streams:
            for reader in self._streams.values():
                reader.stop()

    def _background_inference_loop(self) -> None:
        """Continuously process frames across all sources in headless API mode."""

        min_interval = 1.0 / self._config.max_fps if self._config.max_fps else 0.0
        while not self._worker_stop.is_set():
            t0 = time.perf_counter()
            results = self.step_all_sources()
            if not results:
                if self.all_exhausted:
                    break
                self._worker_stop.wait(0.05)
                continue
            if min_interval > 0.0:
                remaining = min_interval - (time.perf_counter() - t0)
                if remaining > 0.0:
                    self._worker_stop.wait(remaining)

    def switch_source(self, new_source: int | str, source_id: str | None = None) -> None:
        """Switch a video source and reset its cached inference state and object tracks."""

        key = self._resolve_source_key(source_id)
        self._streams[key].switch_source(new_source)
        self._trackers[key].reset()
        with self._lock:
            self._last_results[key] = None
            self._last_ticks[key] = None
            self._fps_map[key] = 0.0

    def _record_result(self, key: str, result: InferenceResult) -> None:
        """Store the latest result for ``key`` and update its exponential-moving-average FPS."""

        now = time.perf_counter()
        with self._lock:
            prev_tick = self._last_ticks.get(key)
            if prev_tick is not None:
                dt = max(now - prev_tick, 1e-6)
                inst_fps = 1.0 / dt
                prev_fps = self._fps_map.get(key, 0.0)
                self._fps_map[key] = inst_fps if prev_fps == 0.0 else 0.8 * prev_fps + 0.2 * inst_fps
            self._last_ticks[key] = now
            self._last_results[key] = result

    def step_headless(self, source_id: str | None = None) -> InferenceResult | None:
        """Grab one frame from ``source_id`` (or primary source) and run inference + tracking."""

        key = self._resolve_source_key(source_id)
        frame = self._streams[key].read()
        if frame is None:
            return None
        tracker = self._trackers[key]
        result = self._pipeline.process_frame(frame, tracker=tracker)
        self._record_result(key, result)
        return result

    def step_all_sources(self) -> dict[str, InferenceResult]:
        """Grab and process one frame from each active source."""

        outputs: dict[str, InferenceResult] = {}
        for key in self._streams:
            res = self.step_headless(source_id=key)
            if res is not None:
                outputs[key] = res
        return outputs

    def get_current_result(self, fresh: bool = False, source_id: str | None = None) -> InferenceResult | None:
        """Return the latest inference result for ``source_id``, running on-demand if stale or ``fresh=True``."""

        key = self._resolve_source_key(source_id)
        with self._lock:
            cached = self._last_results.get(key)
            last_tick = self._last_ticks.get(key)

        is_stale = last_tick is None or (time.perf_counter() - last_tick) > constants.STALE_RESULT_SECONDS
        if fresh or cached is None or is_stale:
            latest = self.step_headless(source_id=key)
            return latest if latest is not None else cached

        return cached

    def build_query_response(
        self,
        fresh: bool = False,
        min_duration: float | None = None,
        label: str | None = None,
        det_label: str | None = None,
        cls_label: str | None = None,
        source_id: str | None = None,
    ) -> InferenceQueryResponse:
        """Build a structured InferenceQueryResponse with optional duration, label, and source filters."""

        key = self._resolve_source_key(source_id)
        stream_src = self._streams[key].source
        result = self.get_current_result(fresh=fresh, source_id=key)
        if result is None:
            return InferenceQueryResponse(
                camera_source=stream_src,
                timestamp=datetime.now(timezone.utc),
                latency_ms=0.0,
                num_detections=0,
                results=[],
            )

        items = [item.to_schema() for item in result.detections]
        if min_duration is not None:
            items = [i for i in items if i.duration_seconds >= min_duration]
        if label is not None:
            items = [i for i in items if i.label == label]
        if det_label is not None:
            items = [i for i in items if i.det_label == det_label]
        if cls_label is not None:
            items = [i for i in items if i.cls_label == cls_label]

        return InferenceQueryResponse(
            camera_source=stream_src,
            timestamp=result.timestamp,
            latency_ms=round(result.latency_ms, 2),
            num_detections=len(items),
            results=items,
        )

    def build_multi_source_query_response(
        self,
        fresh: bool = False,
        min_duration: float | None = None,
        label: str | None = None,
        det_label: str | None = None,
        cls_label: str | None = None,
    ) -> MultiSourceQueryResponse:
        """Build a MultiSourceQueryResponse across all active sources."""

        snapshots = {
            key: self.build_query_response(
                fresh=fresh,
                min_duration=min_duration,
                label=label,
                det_label=det_label,
                cls_label=cls_label,
                source_id=key,
            )
            for key in self._streams
        }
        return MultiSourceQueryResponse(
            timestamp=datetime.now(timezone.utc),
            num_sources=len(snapshots),
            sources=snapshots,
        )

    def get_state_dict(self) -> dict[str, Any]:
        """Return current telemetry, active settings, and latest detections."""

        with self._lock:
            last_result = self._last_results.get(self._primary_key)
            fps = self._fps_map.get(self._primary_key, 0.0)
            per_source = {
                key: {
                    "source": reader.source,
                    "connected": reader.connected,
                    "exhausted": bool(getattr(reader, "exhausted", False)),
                    "error": reader.error,
                    "fps": round(self._fps_map.get(key, 0.0), 2),
                    "num_detections": len(self._last_results[key].detections) if self._last_results.get(key) else 0,
                }
                for key, reader in self._streams.items()
            }

        return {
            "source": self.stream.source,
            "sources": per_source,
            "connected": self.stream.connected,
            "error": self.stream.error,
            "headless": self._config.headless,
            "fps": round(fps, 2),
            "latency_ms": round(last_result.latency_ms, 2) if last_result else 0.0,
            "timestamp": last_result.timestamp.isoformat() if last_result else None,
            "detections": [item.to_dict() for item in last_result.detections] if last_result else [],
            "settings": self._pipeline.get_settings(),
            "available_filters": available_filters(),
        }


def _start_fastapi_background(
    runtime: InferenceRuntime,
    inference_config: InferenceConfig,
) -> tuple[Any, threading.Thread]:
    """Start FastAPI JSON endpoints on a background daemon thread sharing ``runtime``."""

    from vision_trains.routers import create_inference_app  # pylint: disable=import-outside-toplevel

    uvicorn = require_uvicorn()
    app = create_inference_app(inference_config=inference_config, runtime=runtime)
    server = uvicorn.Server(
        uvicorn.Config(app=app, host=inference_config.host, port=inference_config.port, log_level="info")
    )
    thread = threading.Thread(target=server.run, name="FastAPIQueryServer", daemon=True)
    thread.start()
    local_logger.info(
        "Started optional FastAPI endpoints at http://%s:%d/api/v1/inference",
        inference_config.host,
        inference_config.port,
    )
    return server, thread


def run_deploy_with_viewer(
    inference_config: InferenceConfig,
    max_frames: int | None = None,
    pipeline: InferencePipeline | None = None,
    stream_reader: Any | None = None,
    stream_readers: dict[str, Any] | None = None,
) -> int:
    """Deploy real-time inference displaying one or more live streams in a native OpenCV window.

    FastAPI is **only** started (on a background thread) when ``inference_config.enable_query_endpoints``
    is ``True`` (``--with-fastapi-endpoint``). Otherwise, runs pure PyTorch + OpenCV with zero HTTP overhead.
    """

    viewer_cfg = inference_config.model_copy(update={"headless": False})
    runtime = InferenceRuntime(
        inference_config=viewer_cfg,
        pipeline=pipeline,
        stream_reader=stream_reader,
        stream_readers=stream_readers,
    )
    runtime.start(run_background_worker=False)

    api_server: Any = None
    api_thread: threading.Thread | None = None
    if viewer_cfg.enable_query_endpoints:
        api_server, api_thread = _start_fastapi_background(runtime=runtime, inference_config=viewer_cfg)

    try:
        return run_opencv_viewer(runtime=runtime, inference_config=viewer_cfg, max_frames=max_frames)
    finally:
        if api_server is not None:
            api_server.should_exit = True
        if api_thread is not None:
            api_thread.join(timeout=3.0)
        runtime.stop()


def run_deploy_with_browser(
    inference_config: InferenceConfig,
    pipeline: InferencePipeline | None = None,
    stream_reader: Any | None = None,
    stream_readers: dict[str, Any] | None = None,
) -> None:
    """Deploy real-time inference streaming annotated video to a web browser (MJPEG) via FastAPI."""

    from vision_trains.routers import create_inference_app  # pylint: disable=import-outside-toplevel

    uvicorn = require_uvicorn()
    browser_cfg = inference_config.model_copy(update={"headless": False, "stream_to_browser": True})
    app = create_inference_app(
        inference_config=browser_cfg,
        pipeline=pipeline,
        stream_reader=stream_reader,
        stream_readers=stream_readers,
    )
    local_logger.info(
        "Streaming annotated video to browser at http://%s:%d/ (MJPEG: /video_feed, sources=%s)",
        browser_cfg.host,
        browser_cfg.port,
        browser_cfg.resolved_sources,
    )
    uvicorn.run(app, host=browser_cfg.host, port=browser_cfg.port)


def run_inference_server(inference_config: InferenceConfig) -> None:
    """Launch the headless FastAPI JSON query server via uvicorn."""

    from vision_trains.routers import create_inference_app  # pylint: disable=import-outside-toplevel

    uvicorn = require_uvicorn()
    headless_cfg = inference_config.model_copy(update={"headless": True})
    app = create_inference_app(inference_config=headless_cfg)
    local_logger.info(
        "Starting headless FastAPI inference API at http://%s:%d (sources=%s)",
        headless_cfg.host,
        headless_cfg.port,
        headless_cfg.resolved_sources,
    )
    uvicorn.run(app, host=headless_cfg.host, port=headless_cfg.port)


def run_headless_inference(
    inference_config: InferenceConfig,
    max_frames: int | None = None,
    pipeline: InferencePipeline | None = None,
    stream_reader: Any | None = None,
    stream_readers: dict[str, Any] | None = None,
) -> list[InferenceQueryResponse]:
    """Run headless deployment without any OpenCV GUI window.

    With ``enable_query_endpoints=True``, launches a headless JSON-only FastAPI server
    backed by a continuous tracking worker. Without it, runs a direct headless loop
    printing tracked detection snapshots as JSON lines (exiting cleanly when finite media ends).
    """

    headless_cfg = inference_config.model_copy(update={"headless": True})
    if headless_cfg.enable_query_endpoints:
        run_inference_server(inference_config=headless_cfg)
        return []

    runtime = InferenceRuntime(
        inference_config=headless_cfg,
        pipeline=pipeline,
        stream_reader=stream_reader,
        stream_readers=stream_readers,
    )
    min_interval = 1.0 / headless_cfg.max_fps if headless_cfg.max_fps else 0.0
    snapshots: list[InferenceQueryResponse] = []

    local_logger.info("Starting headless inference loop (sources=%s)", headless_cfg.resolved_sources)
    runtime.start(run_background_worker=False)
    try:
        while max_frames is None or len(snapshots) < max_frames:
            t0 = time.perf_counter()
            step_results = runtime.step_all_sources()
            if not step_results:
                if runtime.all_exhausted:
                    local_logger.info("All finite media sources exhausted. Exiting headless loop.")
                    break
                time.sleep(0.05)
                continue

            for key in step_results:
                if max_frames is not None and len(snapshots) >= max_frames:
                    break
                snapshot = runtime.build_query_response(fresh=False, source_id=key)
                snapshots.append(snapshot)
                print(json.dumps(snapshot.model_dump(mode="json")), flush=True)

            if min_interval > 0.0:
                remaining = min_interval - (time.perf_counter() - t0)
                if remaining > 0.0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        local_logger.info("Headless inference interrupted by user.")
    finally:
        runtime.stop()

    return snapshots
