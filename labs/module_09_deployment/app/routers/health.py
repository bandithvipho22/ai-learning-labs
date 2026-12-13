"""Health and model-info routes."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request

from app.schemas import HealthResponse, ModelInfoResponse

router = APIRouter(tags=["health"])


def _predictor(request: Request):
    """Return the loaded predictor or ``None`` during a failed startup."""
    return getattr(request.app.state, "predictor", None)


@router.get("/health", response_model=HealthResponse, summary="Liveness and model version")
def health(request: Request) -> HealthResponse:
    """Report that the process is alive and whether the model is loaded."""
    predictor = _predictor(request)
    started = getattr(request.app.state, "started_at", time.perf_counter())
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        model_version=str(predictor.meta["version"]) if predictor is not None else None,
        classes=list(predictor.classes) if predictor is not None else [],
        uptime_seconds=round(time.perf_counter() - started, 3),
        api_version=settings.api_version,
    )


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Model contract, checksums and review threshold",
)
def model_info(request: Request) -> ModelInfoResponse:
    """Return metadata that clients need to interpret predictions."""
    predictor = _predictor(request)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return ModelInfoResponse(**predictor.info())
