"""Image prediction routes with upload validation and batching."""

from __future__ import annotations

import logging
import time

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from app.schemas import BatchPredictionResponse, PredictionResponse
from serving.preprocessing import ImageDecodeError, ImageTooLargeError, decode_image_bytes

logger = logging.getLogger("app.predict")

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png"}
MAX_BATCH_FILES = 8
router = APIRouter(tags=["prediction"])


def _predictor(request: Request):
    """Return the model from application state or raise 503."""
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return predictor


async def _decode_upload(request: Request, file: UploadFile):
    """Validate one upload and return an RGB image.

    Raises:
        HTTPException: 415 for a wrong content type, 413 above the size limit,
            400 when the bytes cannot be decoded.
    """
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPEG or PNG image (content type image/jpeg or image/png)",
        )
    limit = request.app.state.settings.max_upload_bytes
    data = await file.read(limit + 1)
    try:
        return decode_image_bytes(data, max_bytes=limit)
    except ImageTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except ImageDecodeError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Classify one JPEG or PNG image",
    responses={
        400: {"description": "Corrupt or undecodable image"},
        413: {"description": "Image larger than the upload limit"},
        415: {"description": "Wrong content type"},
        503: {"description": "Model not loaded"},
    },
)
async def predict(
    request: Request,
    file: UploadFile = File(...),  # noqa: B008 - FastAPI dependency idiom
) -> PredictionResponse:
    """Classify one uploaded image and return label, confidence and probabilities."""
    predictor = _predictor(request)
    image = await _decode_upload(request, file)
    result = predictor.predict_one(image)
    logger.info(
        "predict file=%r label=%s confidence=%.3f uncertain=%s",
        file.filename,
        result["label"],
        result["confidence"],
        result["uncertain"],
    )
    return PredictionResponse(**result)


@router.post(
    "/predict-batch",
    response_model=BatchPredictionResponse,
    summary="Classify up to 8 images in one request",
    responses={
        400: {"description": "Too many files, corrupt image or empty batch"},
        413: {"description": "One file is larger than the upload limit"},
        415: {"description": "Wrong content type"},
        503: {"description": "Model not loaded"},
    },
)
async def predict_batch(
    request: Request,
    files: list[UploadFile] = File(...),  # noqa: B008 - FastAPI dependency idiom
) -> BatchPredictionResponse:
    """Classify a small batch. The limit protects memory and latency."""
    predictor = _predictor(request)
    if len(files) > MAX_BATCH_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"At most {MAX_BATCH_FILES} files per batch; received {len(files)}",
        )
    started = time.perf_counter()
    images = [await _decode_upload(request, upload) for upload in files]
    results = predictor.predict_batch(images)
    total_ms = round((time.perf_counter() - started) * 1000.0, 3)
    logger.info("predict-batch files=%d total_ms=%.1f", len(files), total_ms)
    return BatchPredictionResponse(
        count=len(results),
        predictions=[PredictionResponse(**result) for result in results],
        total_latency_ms=total_ms,
    )
