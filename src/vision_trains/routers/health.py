from typing import Any

from vision_trains.core.inference._deps import require_fastapi
from vision_trains.data_structures.configs import InferenceConfig


def create_health_router(runtime: Any, inference_config: InferenceConfig) -> Any:
    """Create the FastAPI APIRouter exposing service health and deployment mode status."""

    _, APIRouter, _ = require_fastapi()
    router = APIRouter(tags=["Health"])

    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "headless": inference_config.headless,
            "stream_to_browser": inference_config.stream_to_browser,
            "connected": runtime.stream.connected,
            "source": runtime.stream.source,
            "query_endpoints_enabled": inference_config.enable_query_endpoints,
        }

    return router
