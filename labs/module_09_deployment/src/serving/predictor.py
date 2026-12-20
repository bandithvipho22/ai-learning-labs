"""Run model inference and return JSON ready predictions."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
from labkit import get_device
from PIL import Image

from serving.loading import META_NAME, checkpoint_sha256, load_model
from serving.preprocessing import build_eval_transform, to_rgb

logger = logging.getLogger(__name__)

UNCERTAIN_LABEL = "uncertain"


def _resolve_device(device: str | torch.device) -> torch.device:
    """Resolve automatic device selection."""
    if isinstance(device, str) and device == "auto":
        return torch.device(str(get_device()))
    return torch.device(device)


class Predictor:
    """Loaded model with preprocessing and confidence policy."""

    def __init__(
        self,
        model: Any,
        meta: dict[str, Any],
        checkpoint_path: str | Path,
        device: str | torch.device = "auto",
        confidence_threshold: float = 0.6,
    ) -> None:
        """Initialize a predictor from a loaded model."""
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        self.meta = meta
        self.checkpoint_path = Path(checkpoint_path)
        self.device = _resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.confidence_threshold = float(confidence_threshold)
        self.classes = list(meta["classes"])
        self._transform = build_eval_transform(meta["image_size"], meta["mean"], meta["std"])

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "auto",
        confidence_threshold: float = 0.6,
    ) -> Predictor:
        """Load a checkpoint and return a predictor."""
        target_device = _resolve_device(device)
        model, meta, checkpoint = load_model(model_dir, device=target_device)
        return cls(
            model,
            meta,
            checkpoint,
            device=target_device,
            confidence_threshold=confidence_threshold,
        )

    def _decide(self, probabilities: torch.Tensor) -> tuple[int, float, bool]:
        """Return the top class index, confidence and uncertainty flag."""
        confidence, index = probabilities.max(dim=0)
        score = float(confidence)
        return int(index), score, score < self.confidence_threshold

    def predict_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        """Predict a batch of decoded images."""
        if not images:
            return []
        batch = torch.stack([self._transform(to_rgb(image)) for image in images]).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(batch), dim=1).cpu()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        per_image_ms = round(elapsed_ms / len(images), 3)

        results: list[dict[str, Any]] = []
        for row in probabilities:
            index, score, uncertain = self._decide(row)
            top_label = self.classes[index]
            values = row.tolist()
            results.append(
                {
                    "label": UNCERTAIN_LABEL if uncertain else top_label,
                    "top_label": top_label,
                    "confidence": round(score, 6),
                    "probabilities": {
                        name: round(float(value), 6)
                        for name, value in zip(self.classes, values, strict=True)
                    },
                    "uncertain": uncertain,
                    "threshold": self.confidence_threshold,
                    "model_version": str(self.meta["version"]),
                    "latency_ms": per_image_ms,
                }
            )
        return results

    def predict_one(self, image: Image.Image) -> dict[str, Any]:
        """Predict one image and return its result."""
        return self.predict_batch([image])[0]

    def info(self) -> dict[str, Any]:
        """Return model facts for the model info endpoint."""
        meta_path = self.checkpoint_path.with_name(META_NAME)
        return {
            "name": self.meta.get("model_name", "image-classifier"),
            "version": str(self.meta["version"]),
            "architecture": self.meta["architecture"],
            "image_size": int(self.meta["image_size"]),
            "classes": list(self.classes),
            "mean": [float(value) for value in self.meta["mean"]],
            "std": [float(value) for value in self.meta["std"]],
            "training_date": self.meta.get("training_date"),
            "git_commit": self.meta.get("git_commit"),
            "confidence_threshold": self.confidence_threshold,
            "device": str(self.device),
            "checkpoint_sha256": checkpoint_sha256(self.checkpoint_path),
            "meta_sha256": checkpoint_sha256(meta_path) if meta_path.exists() else None,
        }
