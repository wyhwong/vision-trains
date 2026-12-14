from typing import Any

from vision_trains.core.inference._deps import require_fastapi
from vision_trains.data_structures import SettingsUpdateRequest, SourceUpdateRequest


def create_control_router(runtime: Any) -> Any:
    """Create the FastAPI APIRouter for live state telemetry, filter settings, and source switching."""

    _, APIRouter, HTTPException = require_fastapi()
    router = APIRouter(prefix="/api", tags=["Control"])

    @router.get("/state")
    def get_state() -> dict[str, Any]:
        return runtime.get_state_dict()

    @router.post("/settings")
    def update_settings(payload: SettingsUpdateRequest) -> dict[str, Any]:
        try:
            updated = runtime.pipeline.update_settings(
                active_filters=payload.active_filters,
                score_threshold=payload.score_threshold,
                apply_filters_to_model=payload.apply_filters_to_model,
                show_overlays=payload.show_overlays,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"settings": updated}

    @router.post("/source")
    def update_source(payload: SourceUpdateRequest) -> dict[str, Any]:
        if isinstance(payload.source, str) and not payload.source.strip():
            raise HTTPException(status_code=400, detail="source must not be empty.")
        runtime.switch_source(payload.source)
        return {"source": runtime.stream.source, "connected": runtime.stream.connected}

    return router
