from vision_trains.routers.app import create_inference_app
from vision_trains.routers.control import create_control_router
from vision_trains.routers.health import create_health_router
from vision_trains.routers.query import create_query_router
from vision_trains.routers.stream import create_stream_router

__all__ = [
    "create_control_router",
    "create_health_router",
    "create_inference_app",
    "create_query_router",
    "create_stream_router",
]
