"""Prediction storage and deterministic synthetic predictions.

A prediction file is a compressed ``.npz`` archive with these arrays:

``y_true``
    True class name per row.
``y_pred``
    Predicted class name per row (optional; the argmax of ``probs`` is used).
``probs``
    Array of shape ``(n, k)`` with one probability per class and row.
``classes``
    Class names in probability-column order.
``files``
    Optional image paths used by the error gallery.
``meta_json``
    Optional JSON object with model name, parameter count, timing and size.

Keeping one small reader and writer here makes every lab and test use the same
format.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _string_array(values: list[str]) -> np.ndarray:
    """Create a fixed-width Unicode array; ``np.savez`` rejects object arrays."""
    return np.asarray([str(value) for value in values], dtype=str)


@dataclass
class PredictionSet:
    """Predictions for one model on one test set.

    Attributes:
        y_true: True class names.
        y_pred: Predicted class names.
        probs: Probability matrix with shape ``(n, len(classes))``.
        classes: Class names in probability-column order.
        files: Image paths, one per row. Synthetic runs use descriptive names
            that do not exist on disk; the error gallery then draws a placeholder.
        meta: Model metadata such as parameters, milliseconds per image and
            size in megabytes.
    """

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
        unknown = set(self.y_true) | set(self.y_pred)
        unknown -= set(self.classes)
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
        """Return the number of rows."""
        return int(len(self.y_true))

    @property
    def class_to_index(self) -> dict[str, int]:
        """Map class name to probability-column index."""
        return {name: index for index, name in enumerate(self.classes)}

    def true_indices(self) -> np.ndarray:
        """Return integer class ids for the true labels."""
        mapping = self.class_to_index
        return np.asarray([mapping[name] for name in self.y_true], dtype=int)

    def pred_indices(self) -> np.ndarray:
        """Return integer class ids for the predicted labels."""
        mapping = self.class_to_index
        return np.asarray([mapping[name] for name in self.y_pred], dtype=int)

    def correct(self) -> np.ndarray:
        """Return 0/1 correctness flags."""
        return (self.y_true == self.y_pred).astype(int)

    def confidence(self) -> np.ndarray:
        """Return the probability assigned to the predicted class."""
        return np.asarray(self.probs[np.arange(len(self)), self.pred_indices()], dtype=float)

    def true_probability(self) -> np.ndarray:
        """Return the probability assigned to the true class."""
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
    """Write a prediction archive.

    Args:
        path: Destination ``.npz`` path.
        y_true: True class names.
        y_pred: Predicted class names.
        probs: Probability matrix with shape ``(n, k)``.
        classes: Class names in column order.
        files: Optional image paths.
        meta: Optional JSON-serialisable model metadata.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = len(np.asarray(y_true))
    payload: dict[str, Any] = {
        "y_true": _string_array(list(y_true)),
        "y_pred": _string_array(list(y_pred)),
        "probs": np.asarray(probs, dtype=float),
        "classes": _string_array(classes),
        "files": _string_array(files or [f"row_{i:05d}.png" for i in range(rows)]),
        "meta_json": np.asarray(json.dumps(meta or {})),
    }
    np.savez_compressed(destination, **payload)
    return destination


def load_predictions(path: str | Path) -> PredictionSet:
    """Read a prediction archive written by :func:`save_predictions`.

    Args:
        path: ``.npz`` path.

    Returns:
        A validated :class:`PredictionSet`.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If required arrays are missing or inconsistent.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"prediction file not found: {source}")
    with np.load(source, allow_pickle=False) as archive:
        if "probs" not in archive or "y_true" not in archive:
            raise ValueError("prediction archive needs at least y_true and probs")
        probs = np.asarray(archive["probs"], dtype=float)
        y_true = [str(value) for value in archive["y_true"].tolist()]
        classes = (
            [str(value) for value in archive["classes"].tolist()]
            if "classes" in archive
            else sorted(set(y_true))
        )
        if "y_pred" in archive:
            y_pred = [str(value) for value in archive["y_pred"].tolist()]
        else:
            indices = np.argmax(probs, axis=1)
            y_pred = [classes[int(index)] for index in indices]
        files = [str(value) for value in archive["files"].tolist()] if "files" in archive else []
        meta: dict[str, Any] = {}
        if "meta_json" in archive:
            raw = archive["meta_json"]
            text = str(raw.item()) if raw.size == 1 else "{}"
            try:
                loaded = json.loads(text)
            except json.JSONDecodeError:
                logger.warning("Ignoring unreadable meta_json in %s", source)
                loaded = {}
            if isinstance(loaded, dict):
                meta = loaded

    return PredictionSet(
        y_true=np.asarray(y_true),
        y_pred=np.asarray(y_pred),
        probs=probs,
        classes=classes,
        files=files,
        meta=meta,
    )


def make_synthetic_predictions(
    n_per_class: int = 80,
    classes: tuple[str, ...] = ("cat", "dog", "bird"),
    accuracy: float = 0.82,
    seed: int = 42,
) -> PredictionSet:
    """Create realistic-looking predictions without training a model.

    Each row gets a true label and a predicted label. With probability
    ``accuracy`` the prediction is correct; otherwise it is one of the other
    classes. Probabilities are then built so the predicted class has the
    largest value, with a spread of confidence values from low to high.

    Args:
        n_per_class: Rows per class. Must be positive.
        classes: Class names. At least two are required.
        accuracy: Target accuracy between 0 and 1.
        seed: Generator seed.

    Returns:
        A deterministic :class:`PredictionSet` with synthetic file names and
        plausible model metadata.

    Raises:
        ValueError: If there are fewer than two classes or a value is invalid.
    """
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

    for class_index, class_name in enumerate(class_names):
        for position in range(n_per_class):
            correct = bool(generator.random() < accuracy)
            if correct:
                predicted_index = class_index
            else:
                choices = [index for index in range(len(class_names)) if index != class_index]
                predicted_index = int(generator.choice(choices))
            confidence = float(generator.uniform(0.55, 0.97))
            remaining = 1.0 - confidence
            if len(class_names) == 2:
                weights = np.array([1.0])
            else:
                weights = generator.dirichlet(np.ones(len(class_names) - 1))
            probabilities = np.empty(len(class_names), dtype=float)
            others = [index for index in range(len(class_names)) if index != predicted_index]
            probabilities[predicted_index] = confidence
            for other, weight in zip(others, weights, strict=True):
                probabilities[other] = remaining * float(weight)
            probabilities /= probabilities.sum()

            true_labels.append(class_name)
            predicted_labels.append(class_names[predicted_index])
            rows.append(probabilities)
            files.append(f"test/{class_name}/{class_name}_{position:04d}.png")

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
    """Return a weaker copy of a prediction set for comparison practice.

    A fraction of the rows is flipped to a different predicted class. The
    probabilities are rebuilt so the new predicted class has the largest value.

    Args:
        predictions: Source predictions.
        flip_fraction: Share of rows to flip, between 0 and 1.
        seed: Generator seed.
        model_name: Name stored in the copied metadata.

    Returns:
        A new :class:`PredictionSet` with the same true labels and files.

    Raises:
        ValueError: If ``flip_fraction`` is outside the open interval 0 to 1.
    """
    if not 0.0 < flip_fraction < 1.0:
        raise ValueError("flip_fraction must be between 0 and 1")
    generator = np.random.default_rng(seed)
    mapping = predictions.class_to_index
    probabilities = predictions.probs.copy()
    predicted = predictions.y_pred.copy()
    flips = generator.random(len(predictions)) < flip_fraction
    for index in np.flatnonzero(flips):
        current = mapping[predicted[index]]
        choices = [value for value in range(len(predictions.classes)) if value != current]
        new_index = int(generator.choice(choices))
        predicted[index] = predictions.classes[new_index]
        confidence = float(generator.uniform(0.55, 0.9))
        remaining = 1.0 - confidence
        probabilities[index] = 0.0
        probabilities[index, new_index] = confidence
        others = [value for value in range(len(predictions.classes)) if value != new_index]
        weights = generator.dirichlet(np.ones(len(others)))
        probabilities[index, others] = remaining * weights
        probabilities[index] /= probabilities[index].sum()

    meta = dict(predictions.meta)
    meta["model"] = model_name
    meta["parameters"] = int(meta.get("parameters", 128_456)) // 3
    meta["ms_per_image"] = round(float(meta.get("ms_per_image", 7.4)) * 1.6, 2)
    meta["size_mb"] = round(float(meta.get("size_mb", 0.52)) * 0.35, 2)
    return PredictionSet(
        y_true=predictions.y_true.copy(),
        y_pred=predicted,
        probs=probabilities,
        classes=list(predictions.classes),
        files=list(predictions.files),
        meta=meta,
    )
