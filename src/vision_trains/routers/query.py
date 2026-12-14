from typing import Any

from vision_trains.core.inference._deps import require_fastapi
from vision_trains.data_structures import InferenceQueryResponse, MultiSourceQueryResponse, TrackedDetectionSchema


def create_query_router(runtime: Any) -> Any:
    """Create the optional FastAPI APIRouter exposing tracked detection/classification query endpoints."""

    _, APIRouter, HTTPException = require_fastapi()
    router = APIRouter(prefix="/api/v1/inference", tags=["Inference Query"])

    @router.get("", response_model=InferenceQueryResponse)
    def query_inference(fresh: bool = False, source: str | None = None) -> InferenceQueryResponse:
        """Return the current detection, classification, tracking, and duration-of-existence results."""

        try:
            return runtime.build_query_response(fresh=fresh, source_id=source)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/sources", response_model=MultiSourceQueryResponse)
    def query_all_sources(
        fresh: bool = False,
        min_duration: float | None = None,
        label: str | None = None,
        det_label: str | None = None,
        cls_label: str | None = None,
    ) -> MultiSourceQueryResponse:
        """Return live inference snapshots aggregated across all active video/media sources."""

        return runtime.build_multi_source_query_response(
            fresh=fresh,
            min_duration=min_duration,
            label=label,
            det_label=det_label,
            cls_label=cls_label,
        )

    @router.get("/tracks", response_model=InferenceQueryResponse)
    def query_tracks(
        fresh: bool = False,
        min_duration: float | None = None,
        label: str | None = None,
        det_label: str | None = None,
        cls_label: str | None = None,
        source: str | None = None,
    ) -> InferenceQueryResponse:
        """Query currently tracked objects with optional minimum existence duration, class, and source filters."""

        try:
            return runtime.build_query_response(
                fresh=fresh,
                min_duration=min_duration,
                label=label,
                det_label=det_label,
                cls_label=cls_label,
                source_id=source,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.get("/tracks/{track_id}", response_model=TrackedDetectionSchema)
    def query_track_by_id(track_id: int, fresh: bool = False, source: str | None = None) -> TrackedDetectionSchema:
        """Return live tracking details and duration of existence for a specific ``track_id``."""

        try:
            response = runtime.build_query_response(fresh=fresh, source_id=source)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        for item in response.results:
            if item.track_id == track_id:
                return item
        raise HTTPException(status_code=404, detail=f"Track ID {track_id} not found in current frame.")

    return router
