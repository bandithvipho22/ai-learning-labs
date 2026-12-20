"""FastAPI application factory and module-level ``app``.

Run from the module root::

    uvicorn app.main:app --host 127.0.0.1 --port 8000

The model is loaded once in the lifespan and reused by every request. Tests use
``create_app(model_dir=...)`` with a temporary checkpoint, so they never touch
the production model or the network.
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from serving.predictor import Predictor

from app.config import Settings
from app.routers import health, predict

logger = logging.getLogger("app")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    settings: Settings | None = None,
    model_dir: str | Path | None = None,
    confidence_threshold: float | None = None,
) -> FastAPI:
    """Build a FastAPI application with a model-loading lifespan.

    Args:
        settings: Full settings object. When supplied, the other arguments are
            ignored.
        model_dir: Model folder override (otherwise ``MODEL_DIR`` /
            ``MODEL_PATH`` / ``outputs/model``).
        confidence_threshold: Review threshold override.

    Returns:
        A configured application. The model is not loaded until the lifespan
        starts, so importing the module is cheap and testable.
    """
    resolved = settings or Settings.from_env(
        model_dir=model_dir,
        confidence_threshold=confidence_threshold,
    )
    logging.getLogger("app").setLevel(getattr(logging, resolved.log_level, logging.INFO))

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        """Load the model once at startup and release it at shutdown."""
        application.state.settings = resolved
        application.state.started_at = time.perf_counter()
        logger.info("Loading model from %s", resolved.model_dir)
        try:
            predictor = Predictor.from_model_dir(
                resolved.model_dir,
                device=resolved.device,
                confidence_threshold=resolved.confidence_threshold,
            )
        except Exception as error:  # noqa: BLE001 - startup must explain any failure
            logger.exception("Could not load the model: %s", error)
            raise RuntimeError(
                f"Could not load the model from {resolved.model_dir}. "
                "Train it first: python -m serving.train --smoke"
            ) from error
        application.state.predictor = predictor
        logger.info(
            "Model ready: %s %s with classes %s",
            predictor.meta.get("model_name", "image-classifier"),
            predictor.meta["version"],
            predictor.classes,
        )
        try:
            yield
        finally:
            application.state.predictor = None
            logger.info("Model released")

    application = FastAPI(
        title="Image classifier API",
        version=resolved.api_version,
        description=(
            "Upload a JPEG or PNG image and receive a class label, confidence and "
            "per-class probabilities. Predictions below the confidence threshold "
            "are marked 'uncertain' for human review."
        ),
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def log_request(request: Request, call_next):
        """Record method, path, status and latency for every request."""
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
        logger.info(
            "%s %s -> %s %.1f ms",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    application.include_router(health.router)
    application.include_router(predict.router)

    @application.get("/", include_in_schema=False, response_class=FileResponse)
    def upload_page() -> FileResponse:
        """Serve the tiny HTML upload page."""
        page = STATIC_DIR / "index.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="Upload page not found")
        return FileResponse(page, media_type="text/html")

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
