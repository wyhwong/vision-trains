from contextlib import asynccontextmanager
from typing import Any

from vision_trains.core.inference._deps import require_fastapi
from vision_trains.core.inference.pipeline import InferencePipeline
from vision_trains.core.inference.server import InferenceRuntime
from vision_trains.core.inference.stream import VideoStreamReader
from vision_trains.data_structures.configs import InferenceConfig
from vision_trains.routers.control import create_control_router
from vision_trains.routers.health import create_health_router
from vision_trains.routers.query import create_query_router
from vision_trains.routers.stream import create_stream_router


def create_inference_app(
    inference_config: InferenceConfig,
    runtime: InferenceRuntime | None = None,
    pipeline: InferencePipeline | None = None,
    stream_reader: VideoStreamReader | None = None,
    stream_readers: dict[str, Any] | None = None,
) -> Any:
    """Create the FastAPI JSON API application for querying live tracked inference results.

    When ``runtime`` is provided (e.g. shared with the native OpenCV viewer during ``deploy``),
    FastAPI does not take ownership of starting or stopping the stream. When ``runtime`` is
    omitted (e.g. ``deploy-headless --with-fastapi-endpoint``), FastAPI manages the background
    inference worker lifecycle automatically.
    """

    FastAPI, _, _ = require_fastapi()
    owns_runtime = runtime is None
    active_runtime = runtime or InferenceRuntime(
        inference_config=inference_config,
        pipeline=pipeline,
        stream_reader=stream_reader,
        stream_readers=stream_readers,
    )

    @asynccontextmanager
    async def lifespan(_app: Any):
        if owns_runtime:
            active_runtime.start(run_background_worker=inference_config.headless or inference_config.stream_to_browser)
        try:
            yield
        finally:
            if owns_runtime:
                active_runtime.stop()

    app = FastAPI(title="vision-trains Inference Query API", lifespan=lifespan)
    app.state.runtime = active_runtime

    app.include_router(create_health_router(runtime=active_runtime, inference_config=inference_config))
    app.include_router(create_control_router(runtime=active_runtime))

    if inference_config.stream_to_browser and not inference_config.headless:
        app.include_router(create_stream_router(runtime=active_runtime, inference_config=inference_config))

    if inference_config.enable_query_endpoints:
        app.include_router(create_query_router(runtime=active_runtime))

    return app
