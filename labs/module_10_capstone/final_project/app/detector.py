"""Pretrained pet object detector used for the demo bounding box."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)

PET_LABELS = ("cat", "dog")
DETECTION_THRESHOLD = 0.35


@lru_cache(maxsize=1)
def _load_pretrained_detector() -> tuple[torch.nn.Module, list[str], Any]:
    """Load the pretrained COCO detector once per process."""
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights).eval()
    return model, list(weights.meta["categories"]), weights.transforms()


class PetDetector:
    """Find cat and dog boxes with a pretrained SSDLite COCO detector."""

    def __init__(self, model: torch.nn.Module, categories: list[str], transform: Any) -> None:
        self.model = model
        self.categories = categories
        self.transform = transform

    @classmethod
    def from_pretrained(cls) -> PetDetector:
        """Return a detector backed by cached torchvision COCO weights."""
        model, categories, transform = _load_pretrained_detector()
        return cls(model=model, categories=categories, transform=transform)

    def detect(
        self, image: Image.Image, preferred_label: str | None = None
    ) -> dict[str, Any] | None:
        """Return the best cat/dog box, preferring the classifier's label."""
        rgb = image.convert("RGB")
        width, height = rgb.size
        tensor = self.transform(rgb)
        with torch.inference_mode():
            predictions = self.model([tensor])[0]

        candidates: list[dict[str, Any]] = []
        for box, label_index, score in zip(
            predictions["boxes"],
            predictions["labels"],
            predictions["scores"],
            strict=False,
        ):
            label = self.categories[int(label_index)]
            confidence = float(score)
            if label not in PET_LABELS or confidence < DETECTION_THRESHOLD:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            candidates.append(
                {
                    "label": label,
                    "score": confidence,
                    "bbox": {
                        "x1": max(0.0, min(1.0, x1 / width)),
                        "y1": max(0.0, min(1.0, y1 / height)),
                        "x2": max(0.0, min(1.0, x2 / width)),
                        "y2": max(0.0, min(1.0, y2 / height)),
                    },
                }
            )

        if not candidates:
            return None

        matching = [item for item in candidates if item["label"] == preferred_label]
        chosen = max(matching or candidates, key=lambda item: item["score"])
        bbox = chosen["bbox"]
        if bbox["x2"] <= bbox["x1"] or bbox["y2"] <= bbox["y1"]:
            return None
        return {
            "bbox": bbox,
            "label": chosen["label"],
            "score": chosen["score"],
            "localization_method": "ssdlite-coco",
        }
