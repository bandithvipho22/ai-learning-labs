"""Turn decoded images into JSON-friendly predictions.

The predictor owns one model instance. The FastAPI lifespan creates it once at
startup and every request reuses it. It returns plain Python numbers, never
tensors, because JSON cannot encode tensors.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from PIL import Image

from serving.loading import checkpoint_sha256, load_model
from serving.preprocessing import preprocess_image, to_rgb

logger = logging.getLogger(__name__)

UNCERTAIN_LABEL = "uncertain"


class Predictor:
    """A loaded model plus its preprocessing and decision policy."""

    def __init__(
        self,
        model: Any,
        meta: dict[str, Any],
        checkpoint_path: str | Path,
        device: str = "auto",
        confidence_threshold: float = 0.6,
    ) -> None:
        """Store a ready model and its contract.

        Args:
            model: Model in evaluation mode.
            meta: Validated model metadata.
            checkpoint_path: Path used for the checksum in ``/model-info``.
            device: Device string used for inference.
            confidence_threshold: Below this top probability the label becomes
                ``uncertain`` so a person can review it.
        """
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        import torch

        self.model = model
        self.meta = meta
        self.checkpoint_path = Path(checkpoint_path)
        if device == "auto":
            from labkit import get_device

            device = str(get_device())
        self.device = torch.device(device)
        self.confidence_threshold = float(confidence_threshold)
        self.classes = list(meta["classes"])
        self._loaded_at = time.time()

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        device: str = "auto",
        confidence_threshold: float = 0.6,
    ) -> Predictor:
        """Load a model folder and return a predictor.

        Args:
            model_dir: Folder with ``model.pt`` and ``model_meta.json``.
            device: ``cpu``, ``cuda`` or ``mps``.
            confidence_threshold: Review threshold.

        Returns:
            A predictor ready for calls.
        """
        if device == "auto":
            from labkit import get_device

            device = str(get_device())
        model, meta, checkpoint = load_model(model_dir, device=device)
        return cls(
            model, meta, checkpoint, device=device, confidence_threshold=confidence_threshold
        )

    def _decide(self, probabilities: Any) -> tuple[int, float, bool]:
        """Return top class index, confidence and uncertainty flag."""
        confidence, index = probabilities.max(dim=0)
        score = float(confidence)
        return int(index), score, score < self.confidence_threshold

    def predict_batch(self, images: list[Image.Image]) -> list[dict[str, Any]]:
        """Predict a batch of decoded images.

        Args:
            images: RGB images from :func:`serving.preprocessing.decode_image_bytes`.

        Returns:
            One dictionary per image with ``label``, ``top_label``,
            ``confidence``, ``probabilities``, ``uncertain``, ``threshold``,
            ``model_version`` and ``latency_ms``.
        """
        import torch

        if not images:
            return []
        tensors = [preprocess_image(to_rgb(image), self.meta) for image in images]
        batch = torch.cat(tensors, dim=0).to(self.device)
        started = time.perf_counter()
        with torch.inference_mode():
            logits = self.model(batch)
            probabilities = torch.softmax(logits, dim=1).cpu()
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        per_image_ms = round(elapsed_ms / len(images), 3)

        results: list[dict[str, Any]] = []
        for row in probabilities:
            index, score, uncertain = self._decide(row)
            top_label = self.classes[index]
            results.append(
                {
                    "label": UNCERTAIN_LABEL if uncertain else top_label,
                    "top_label": top_label,
                    "confidence": round(score, 6),
                    "probabilities": {
                        name: round(float(value), 6)
                        for name, value in zip(self.classes, row.tolist(), strict=True)
                    },
                    "uncertain": uncertain,
                    "threshold": self.confidence_threshold,
                    "model_version": str(self.meta["version"]),
                    "latency_ms": per_image_ms,
                }
            )
        return results

    def predict_one(self, image: Image.Image) -> dict[str, Any]:
        """Predict one image and return its result dictionary."""
        return self.predict_batch([image])[0]

    def info(self) -> dict[str, Any]:
        """Return the model facts exposed by ``/model-info``.

        Returns:
            JSON-friendly metadata, checksums and the review threshold.
        """
        meta_path = self.checkpoint_path.with_name("model_meta.json")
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
