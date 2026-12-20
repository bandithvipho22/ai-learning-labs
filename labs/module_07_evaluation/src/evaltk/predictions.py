"""Prediction archive serialization and synthetic test prediction generators."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _string_array(values: list[str]) -> np.ndarray:
    return np.asarray([str(value) for value in values], dtype=str)


@dataclass
class PredictionSet:
    """Validated predictions, class probabilities, file paths, and model metadata."""

    y_true: np.ndarray
    y_pred: np.ndarray
    probs: np.ndarray
    classes: list[str]
    files: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.y_true = np.asarray(self.y_true, dtype=str).ravel()
        self.y_pred = np.asarray(self.y_pred, dtype=str).ravel()
        self.probs = np.asarray(self.probs, dtype=float)
        self.classes = [str(name) for name in self.classes]
        self.files = [str(name) for name in self.files]
        self.meta = dict(self.meta)

        if self.probs.ndim != 2:
            raise ValueError("probs must be a two-dimensional array")
        rows, columns = self.probs.shape
        if len(self.y_true) != rows or len(self.y_pred) != rows:
            raise ValueError("y_true, y_pred and probs must have the same number of rows")
        if columns != len(self.classes):
            raise ValueError("probs has a different number of columns than classes")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError("class names must be unique")
        unknown = (set(self.y_true) | set(self.y_pred)) - set(self.classes)
        if unknown:
            raise ValueError(f"labels not present in classes: {sorted(unknown)}")
        if not self.files:
            self.files = [f"row_{index:05d}.png" for index in range(rows)]
        if len(self.files) != rows:
            raise ValueError("files must have one entry per row")
        if not np.all(np.isfinite(self.probs)):
            raise ValueError("probs contains non-finite values")
        if self.probs.size and (self.probs.min() < -1e-6 or self.probs.max() > 1.0 + 1e-6):
            raise ValueError("probs must lie between 0 and 1")

    def __len__(self) -> int:
        """Return total number of evaluated samples."""
        return int(len(self.y_true))

    @property
    def class_to_index(self) -> dict[str, int]:
        """Map class names to column indices in probs."""
        return {name: index for index, name in enumerate(self.classes)}

    def true_indices(self) -> np.ndarray:
        """Return integer class indices matching y_true."""
        mapping = self.class_to_index
        return np.asarray([mapping[name] for name in self.y_true], dtype=int)

    def pred_indices(self) -> np.ndarray:
        """Return integer class indices matching y_pred."""
        mapping = self.class_to_index
        return np.asarray([mapping[name] for name in self.y_pred], dtype=int)

    def correct(self) -> np.ndarray:
        """Return binary correctness indicators matching y_true and y_pred."""
        return (self.y_true == self.y_pred).astype(int)

    def confidence(self) -> np.ndarray:
        """Return predicted probability assigned to the winning class per sample."""
        return np.asarray(self.probs[np.arange(len(self)), self.pred_indices()], dtype=float)

    def true_probability(self) -> np.ndarray:
        """Return predicted probability assigned to the true class per sample."""
        return np.asarray(self.probs[np.arange(len(self)), self.true_indices()], dtype=float)


def save_predictions(
    path: str | Path,
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    classes: list[str],
    files: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save predictions and metadata to a compressed npz archive."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = len(np.asarray(y_true))
    np.savez_compressed(
        destination,
        y_true=_string_array(list(y_true)),
        y_pred=_string_array(list(y_pred)),
        probs=np.asarray(probs, dtype=float),
        classes=_string_array(classes),
        files=_string_array(files or [f"row_{i:05d}.png" for i in range(rows)]),
        meta_json=np.asarray(json.dumps(meta or {})),
    )
    return destination


def load_predictions(path: str | Path) -> PredictionSet:
    """Read and validate a prediction archive from disk."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"prediction file not found: {source}")
    with np.load(source, allow_pickle=False) as archive:
        if "probs" not in archive or "y_true" not in archive:
            raise ValueError("prediction archive needs at least y_true and probs")
        probs = np.asarray(archive["probs"], dtype=float)
        y_true = [str(v) for v in archive["y_true"].tolist()]
        classes = (
            [str(v) for v in archive["classes"].tolist()]
            if "classes" in archive
            else sorted(set(y_true))
        )
        y_pred = (
            [str(v) for v in archive["y_pred"].tolist()]
            if "y_pred" in archive
            else [classes[int(i)] for i in np.argmax(probs, axis=1)]
        )
        files = [str(v) for v in archive["files"].tolist()] if "files" in archive else []
        meta: dict[str, Any] = {}
        if "meta_json" in archive and archive["meta_json"].size == 1:
            try:
                loaded = json.loads(str(archive["meta_json"].item()))
                if isinstance(loaded, dict):
                    meta = loaded
            except json.JSONDecodeError:
                logger.warning("Ignoring unreadable meta_json in %s", source)

    return PredictionSet(
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        probs=probs,
        classes=classes,
        files=files,
        meta=meta,
    )


def _confidence_row(
    num_classes: int,
    chosen_index: int,
    confidence: float,
    generator: np.random.Generator,
) -> np.ndarray:
    weights = np.array([1.0]) if num_classes == 2 else generator.dirichlet(np.ones(num_classes - 1))
    probs = np.empty(num_classes, dtype=float)
    probs[chosen_index] = confidence
    others = [idx for idx in range(num_classes) if idx != chosen_index]
    probs[others] = (1.0 - confidence) * weights
    return probs / probs.sum()


def make_synthetic_predictions(
    n_per_class: int = 80,
    classes: tuple[str, ...] = ("cat", "dog", "bird"),
    accuracy: float = 0.82,
    seed: int = 42,
) -> PredictionSet:
    """Create deterministic synthetic classifier predictions for offline labs."""
    if n_per_class < 1:
        raise ValueError("n_per_class must be positive")
    if len(classes) < 2:
        raise ValueError("at least two classes are required")
    if not 0.0 < accuracy < 1.0:
        raise ValueError("accuracy must be between 0 and 1")

    generator = np.random.default_rng(seed)
    class_names = [str(name) for name in classes]
    true_labels: list[str] = []
    predicted_labels: list[str] = []
    rows: list[np.ndarray] = []
    files: list[str] = []

    for class_idx, class_name in enumerate(class_names):
        for pos in range(n_per_class):
            if generator.random() < accuracy:
                pred_idx = class_idx
            else:
                choices = [i for i in range(len(class_names)) if i != class_idx]
                pred_idx = int(generator.choice(choices))
            conf = float(generator.uniform(0.55, 0.97))
            rows.append(_confidence_row(len(class_names), pred_idx, conf, generator))
            true_labels.append(class_name)
            predicted_labels.append(class_names[pred_idx])
            files.append(f"test/{class_name}/{class_name}_{pos:04d}.png")

    return PredictionSet(
        y_true=np.asarray(true_labels),
        y_pred=np.asarray(predicted_labels),
        probs=np.stack(rows),
        classes=class_names,
        files=files,
        meta={
            "model": "SmallCNN (synthetic)",
            "parameters": 128_456,
            "ms_per_image": 7.4,
            "size_mb": 0.52,
            "source": "make_synthetic_predictions",
            "seed": seed,
        },
    )


def degrade_predictions(
    predictions: PredictionSet,
    flip_fraction: float = 0.12,
    seed: int = 7,
    model_name: str = "Baseline (synthetic)",
) -> PredictionSet:
    """Create a noisier baseline prediction set by flipping a subset of rows."""
    if not 0.0 < flip_fraction < 1.0:
        raise ValueError("flip_fraction must be between 0 and 1")
    generator = np.random.default_rng(seed)
    mapping = predictions.class_to_index
    probs = predictions.probs.copy()
    predicted = predictions.y_pred.copy()
    num_classes = len(predictions.classes)

    for index in np.flatnonzero(generator.random(len(predictions)) < flip_fraction):
        current = mapping[predicted[index]]
        choices = [i for i in range(num_classes) if i != current]
        new_idx = int(generator.choice(choices))
        predicted[index] = predictions.classes[new_idx]
        probs[index] = _confidence_row(
            num_classes, new_idx, float(generator.uniform(0.55, 0.9)), generator
        )

    meta = dict(predictions.meta)
    meta["model"] = model_name
    meta["parameters"] = int(meta.get("parameters", 128_456)) // 3
    meta["ms_per_image"] = round(float(meta.get("ms_per_image", 7.4)) * 1.6, 2)
    meta["size_mb"] = round(float(meta.get("size_mb", 0.52)) * 0.35, 2)
    return PredictionSet(
        y_true=predictions.y_true.copy(),
        y_pred=predicted,
        probs=probs,
        classes=list(predictions.classes),
        files=list(predictions.files),
        meta=meta,
    )
