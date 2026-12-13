"""Pydantic request and response models.

Response models are not decoration: FastAPI validates the returned dictionary,
documents the shape in ``/docs`` and prevents a tensor from accidentally
reaching the JSON encoder.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Answer to ``GET /health``."""

    status: str = Field(description="Always 'ok' when the process is serving.")
    model_loaded: bool
    model_version: str | None = None
    classes: list[str] = Field(default_factory=list)
    uptime_seconds: float
    api_version: str


class PredictionResponse(BaseModel):
    """One prediction returned by ``/predict`` or ``/predict-batch``."""

    label: str = Field(description="Predicted class, or 'uncertain' below the threshold.")
    top_label: str = Field(description="The model's highest-probability class.")
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    uncertain: bool
    threshold: float
    model_version: str
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Answer to ``POST /predict-batch``."""

    count: int
    predictions: list[PredictionResponse]
    total_latency_ms: float


class ModelInfoResponse(BaseModel):
    """Model contract and checksums; no image bytes are revealed."""

    name: str
    version: str
    architecture: str
    image_size: int
    classes: list[str]
    mean: list[float]
    std: list[float]
    training_date: str | None = None
    git_commit: str | None = None
    confidence_threshold: float
    device: str
    checkpoint_sha256: str
    meta_sha256: str | None = None


class EchoRequest(BaseModel):
    """Tiny request model used by the FastAPI basics lab."""

    message: str = Field(min_length=1, max_length=500)
    repeat: int = Field(default=1, ge=1, le=10)


class EchoResponse(BaseModel):
    """Echo of a validated message."""

    echoed: str
    repeat: int
    length: int


class ErrorResponse(BaseModel):
    """FastAPI's standard error body, documented for clients."""

    detail: str
