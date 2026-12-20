"""FastAPI service for the pet species classifier."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import labkit
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from src.data import build_transforms
from src.models import build_model
from src.utils import PROJECT_ROOT, load_checkpoint, read_json

from app.detector import PetDetector
from app.localization import GradCAM

LOGGER = logging.getLogger(__name__)
APP_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}


class BoundingBox(BaseModel):
    """Normalized object box (0-1, relative to the original image)."""

    x1: float
    y1: float
    x2: float
    y2: float


class PredictionResponse(BaseModel):
    """One prediction returned by ``POST /predict``."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    bbox: BoundingBox
    localization_method: str = "grad-cam"
    detected_label: str | None = None
    detection_confidence: float | None = None
    model_version: str | None = None


class HealthResponse(BaseModel):
    """Small status document used by load balancers and humans."""

    status: str
    model_loaded: bool
    classes: list[str]


class Predictor:
    """Load a checkpoint once and turn a PIL image into a prediction."""

    def __init__(
        self,
        model: torch.nn.Module,
        classes: list[str],
        image_size: int,
        device: torch.device,
        model_name: str,
        version: str | None,
        detector: PetDetector | None = None,
    ) -> None:
        self.model = model
        self.classes = classes
        self.image_size = image_size
        self.device = device
        self.model_name = model_name
        self.version = version
        self.transform = build_transforms(image_size, train=False)
        self.gradcam = GradCAM(model)
        self.detector = detector

    @classmethod
    def from_files(
        cls,
        checkpoint_path: str | Path,
        meta_path: str | Path,
        device: torch.device | None = None,
    ) -> Predictor:
        """Load model_meta.json and best.pt from disk."""
        meta = read_json(meta_path)
        classes = list(meta.get("classes", []))
        if len(classes) < 2:
            raise ValueError(f"{meta_path} must list at least two classes")
        image_size = int(meta.get("image_size", 224))
        model_name = str(meta.get("model_name", "smallcnn"))
        model = build_model(model_name, num_classes=len(classes), pretrained=False)
        payload = load_checkpoint(checkpoint_path, map_location="cpu")
        model.load_state_dict(payload.get("state_dict", payload))
        target_device = device or labkit.get_device()
        model.to(target_device)
        model.eval()
        try:
            detector = PetDetector.from_pretrained()
        except (OSError, RuntimeError, ValueError) as exc:
            LOGGER.warning("Pet detector unavailable; using Grad-CAM fallback: %s", exc)
            detector = None
        LOGGER.info("Loaded %s from %s on %s", model_name, checkpoint_path, target_device)
        return cls(
            model=model,
            classes=classes,
            image_size=image_size,
            device=target_device,
            model_name=model_name,
            version=meta.get("created_utc"),
            detector=detector,
        )

    def _classify(self, rgb: Image.Image) -> torch.Tensor:
        """Return class probabilities from the capstone classifier."""
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
        return torch.softmax(logits.float(), dim=1).cpu().squeeze(0)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Predict one RGB image and locate the cat or dog with a box."""
        rgb = image.convert("RGB")
        probabilities = self._classify(rgb)
        index = int(torch.argmax(probabilities))
        label = self.classes[index]
        result: dict[str, Any] = {
            "label": label,
            "confidence": float(probabilities[index]),
            "probabilities": {
                name: float(probabilities[position]) for position, name in enumerate(self.classes)
            },
        }

        detection = self.detector.detect(rgb, preferred_label=label) if self.detector else None
        if detection is not None:
            result.update(
                {
                    "bbox": detection["bbox"],
                    "localization_method": detection["localization_method"],
                    "detected_label": detection["label"],
                    "detection_confidence": detection["score"],
                }
            )
            return result

        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        _, bbox = self.gradcam.analyze(tensor, rgb.size, self.image_size)
        result.update(
            {
                "bbox": bbox,
                "localization_method": "grad-cam",
                "detected_label": None,
                "detection_confidence": None,
            }
        )
        return result

    def info(self) -> dict[str, Any]:
        """Return plain metadata for the ``/model-info`` endpoint."""
        return {
            "model_name": self.model_name,
            "classes": self.classes,
            "image_size": self.image_size,
            "device": str(self.device),
            "version": self.version,
            "max_upload_bytes": MAX_UPLOAD_BYTES,
        }


def create_app(
    checkpoint_path: str | Path | None = None,
    meta_path: str | Path | None = None,
    predictor: Predictor | None = None,
) -> FastAPI:
    """Build the FastAPI application and load the model once at startup."""
    checkpoint = Path(checkpoint_path) if checkpoint_path else PROJECT_ROOT / "models" / "best.pt"
    meta_file = Path(meta_path) if meta_path else PROJECT_ROOT / "models" / "model_meta.json"
    holder: dict[str, Any] = {"predictor": predictor, "load_error": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        if holder["predictor"] is None:
            try:
                holder["predictor"] = Predictor.from_files(checkpoint, meta_file)
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                holder["load_error"] = str(exc)
                LOGGER.warning("Model not loaded: %s", exc)
        app.state.predictor = holder["predictor"]
        app.state.load_error = holder["load_error"]
        yield

    app = FastAPI(
        title="Pet Species Classifier",
        description="Cats versus dogs. Upload a JPEG, PNG or WebP image up to 5 MB.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    def root() -> dict[str, str]:
        return {
            "message": "Pet Species Classifier",
            "demo": "/demo",
            "docs": "/docs",
            "health": "/health",
        }

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/demo", response_class=FileResponse, include_in_schema=False)
    def demo() -> FileResponse:
        return FileResponse(TEMPLATES_DIR / "index.html", media_type="text/html")

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        current: Predictor | None = holder["predictor"]
        return HealthResponse(
            status="ok" if current is not None else "degraded",
            model_loaded=current is not None,
            classes=current.classes if current is not None else [],
        )

    @app.get("/model-info")
    def model_info() -> dict[str, Any]:
        current: Predictor | None = holder["predictor"]
        if current is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model is not loaded: {holder['load_error'] or 'no checkpoint'}",
            )
        return current.info()

    @app.post("/predict", response_model=PredictionResponse)
    async def predict(
        file: Annotated[UploadFile, File(description="Image to classify")],
    ) -> PredictionResponse:
        current: Predictor | None = holder["predictor"]
        if current is None:
            raise HTTPException(
                status_code=503,
                detail=f"Model is not loaded: {holder['load_error'] or 'no checkpoint'}",
            )
        if file.content_type not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=415,
                detail=(
                    f"Unsupported content type {file.content_type!r}. "
                    "Upload image/jpeg, image/png or image/webp."
                ),
            )
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"The file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )
        try:
            with Image.open(io.BytesIO(payload)) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="The file is not a valid image.") from exc

        result = current.predict(rgb)
        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            bbox=BoundingBox(**result["bbox"]),
            localization_method=result["localization_method"],
            detected_label=result["detected_label"],
            detection_confidence=result["detection_confidence"],
            model_version=current.version,
        )

    return app


app = create_app()
