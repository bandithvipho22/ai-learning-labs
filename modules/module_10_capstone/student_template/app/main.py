"""STUDENT TEMPLATE — FastAPI service.

Your job:
1. Load the checkpoint once at startup (lifespan), not on every request.
2. Reuse the exact evaluation preprocessing from ``src.data``.
3. Implement ``GET /health`` and ``POST /predict``.
4. Validate the upload: content type, 5 MB limit, non-empty, decodable image.
5. Return the label, confidence and probabilities. Add a reject rule if the top
   confidence is too low.

Hints:
- ``build_transforms`` from your data module must match evaluation.
- Use ``TestClient`` in tests with a tiny checkpoint; never download anything.
- Read the request as bytes, open it with ``PIL.Image.open(io.BytesIO(...))`` and
  convert to RGB before the transform.

The reference solution is in ``../reference_project/app/main.py``.
"""

from __future__ import annotations

import logging
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

LOGGER = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


class PredictionResponse(BaseModel):
    """One prediction returned by ``POST /predict``."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str | None = None


class HealthResponse(BaseModel):
    """Status document used by load balancers and humans."""

    status: str
    model_loaded: bool
    classes: list[str]


def create_app(
    checkpoint_path: str | None = None,
    meta_path: str | None = None,
    predictor: Any | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    TODO: load the model once in a lifespan function and store it on
    ``app.state``. Tests will pass a tiny checkpoint or a fake predictor.
    """
    app = FastAPI(title="My Image Classifier", version="0.1.0")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        # TODO: report the real load state and class list.
        return HealthResponse(status="degraded", model_loaded=False, classes=[])

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(file: Annotated[UploadFile, File(description="Image to classify")]) -> PredictionResponse:
        # TODO: validate file.content_type, size and decoding before predicting.
        raise HTTPException(status_code=501, detail="TODO: implement /predict")

    return app


app = create_app()
