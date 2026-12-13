"""Small shared helpers: seeds, configuration, metrics and CSV files.

The module keeps project-specific logic here so that ``train.py``,
``evaluate.py`` and ``tune.py`` do not repeat it. Everything is deliberately
plain Python: a learner should be able to read one function and know what it
does.
"""

from __future__ import annotations

import copy
import csv
import json
import logging
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from labkit import set_seed
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLASSES = ("cat", "dog")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

EXPERIMENT_FIELDS = [
    "run",
    "timestamp_utc",
    "model",
    "dataset",
    "image_size",
    "batch_size",
    "epochs",
    "lr",
    "val_accuracy",
    "val_loss",
    "test_accuracy",
    "seconds",
    "notes",
]

SMOKE_DATA = {
    "source": "synthetic",
    "root": "data/synthetic",
    "classes": ["cat", "dog"],
    "per_class": 40,
    "image_size": 64,
    "synthetic_size": 96,
    "download": False,
}
SMOKE_MODEL = {"name": "smallcnn", "pretrained": False, "dropout": 0.2}
SMOKE_TRAIN = {
    "epochs": 3,
    "batch_size": 16,
    "lr": 0.001,
    "weight_decay": 0.0001,
    "num_workers": 0,
    "output_dir": "outputs/smoke",
}


def project_path(*parts: str) -> Path:
    """Return a path relative to the project root.

    Args:
        *parts: Path components, for example ``"data", "pets_mini"``.

    Returns:
        Absolute path inside the project folder.
    """
    return PROJECT_ROOT.joinpath(*parts)


def utc_now() -> str:
    """Return a readable UTC timestamp for reports and metadata."""
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def seed_everything(seed: int = 42) -> int:
    """Seed Python, NumPy and PyTorch and log the value.

    Args:
        seed: Non-negative integer seed.

    Returns:
        The seed that was applied.
    """
    applied = set_seed(seed, deterministic=True)
    LOGGER.info("Random seed set to %d", applied)
    return applied


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a new dictionary with ``override`` merged into ``base``.

    Nested dictionaries are merged recursively; every other value is replaced.

    Args:
        base: Default configuration.
        override: Values that win.

    Returns:
        A new dictionary. Neither input is modified.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML configuration file.

    Args:
        path: YAML file path.

    Returns:
        Parsed mapping.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    from labkit import load_yaml

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Config not found: {source}")
    return load_yaml(source)


def apply_smoke_overrides(config: dict[str, Any]) -> dict[str, Any]:
    """Force a configuration into the tiny, CPU-friendly smoke mode.

    Smoke mode always uses synthetic images, a SmallCNN, 64-pixel inputs and
    three short epochs. It never downloads data or pretrained weights.

    Args:
        config: Base configuration.

    Returns:
        A new configuration safe for a quick CPU run.
    """
    merged = deep_merge(config, {"data": SMOKE_DATA, "model": SMOKE_MODEL, "train": SMOKE_TRAIN})
    merged["run_name"] = "smoke"
    return merged


def ensure_dir(path: str | Path) -> Path:
    """Create a folder when missing and return it."""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def format_seconds(seconds: float) -> str:
    """Format a duration as ``1m 05s`` or ``12.3s``."""
    if seconds >= 60:
        minutes, rest = divmod(seconds, 60)
        return f"{int(minutes)}m {rest:04.1f}s"
    return f"{seconds:.1f}s"


class Timer:
    """Context manager that records elapsed wall-clock seconds."""

    def __init__(self) -> None:
        """Create a timer that has not started yet."""
        self.seconds = 0.0
        self._start = 0.0

    def __enter__(self) -> Timer:
        """Start the clock."""
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop the clock."""
        self.seconds = time.perf_counter() - self._start

    def elapsed(self) -> float:
        """Return the most recent elapsed time in seconds."""
        return self.seconds


def count_parameters(model: torch.nn.Module, trainable_only: bool = True) -> int:
    """Count model parameters.

    Args:
        model: Any PyTorch module.
        trainable_only: Count only parameters with ``requires_grad=True``.

    Returns:
        Number of scalar parameters.
    """
    parameters = model.parameters()
    if trainable_only:
        return sum(p.numel() for p in parameters if p.requires_grad)
    return sum(p.numel() for p in parameters)


def save_checkpoint(path: str | Path, model: torch.nn.Module, **metadata: Any) -> Path:
    """Save a model state dictionary plus plain-Python metadata.

    Args:
        path: Destination ``.pt`` file.
        model: Model whose weights are saved.
        **metadata: Strings, numbers, lists or dictionaries stored with it.

    Returns:
        The written path.
    """
    destination = Path(path)
    ensure_dir(destination.parent)
    payload = {"state_dict": model.state_dict(), **metadata}
    torch.save(payload, destination)
    LOGGER.info("Saved checkpoint to %s", destination)
    return destination


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a checkpoint written by :func:`save_checkpoint`.

    ``weights_only=True`` keeps loading safe: the file may contain tensors and
    plain Python values, but no arbitrary code.

    Args:
        path: Checkpoint file.
        map_location: Device used while loading.

    Returns:
        The checkpoint dictionary.

    Raises:
        FileNotFoundError: If the checkpoint is missing.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {source}. Run `python -m src.train --smoke` first."
        )
    payload = torch.load(source, map_location=map_location, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"{source} does not contain a checkpoint dictionary")
    return payload


def bootstrap_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Estimate a confidence interval by resampling the test set.

    Args:
        y_true: Integer ground-truth labels.
        y_pred: Integer predicted labels.
        metric_fn: Function that accepts two arrays and returns one number.
        n_resamples: Number of bootstrap samples.
        confidence: Interval width, for example ``0.95``.
        seed: Seed for the resampling generator.

    Returns:
        Tuple ``(point_estimate, lower, upper)``.

    Raises:
        ValueError: If the inputs are empty or the confidence is invalid.
    """
    true = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    if true.size == 0 or true.size != pred.size:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    point = float(metric_fn(true, pred))
    rng = np.random.default_rng(seed)
    values = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sample = rng.integers(0, true.size, size=true.size)
        values[index] = metric_fn(true[sample], pred[sample])
    alpha = (1.0 - confidence) / 2.0
    lower = float(np.quantile(values, alpha))
    upper = float(np.quantile(values, 1.0 - alpha))
    return point, lower, upper


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-class metrics and a confusion matrix.

    Args:
        y_true: Integer ground-truth labels.
        y_pred: Integer predicted labels.
        class_names: Class names in label order.

    Returns:
        Dictionary with ``accuracy``, ``macro_f1``, ``weighted_f1``,
        ``per_class`` and ``confusion_matrix``.
    """
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = [
        {
            "class": name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, name in enumerate(class_names)
    ]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.average(f1, weights=support)) if support.sum() else 0.0,
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def read_experiment_log(path: str | Path) -> list[dict[str, str]]:
    """Read the experiment log as a list of dictionaries.

    Args:
        path: CSV path.

    Returns:
        Rows in file order, or an empty list when the file is missing.
    """
    source = Path(path)
    if not source.exists():
        return []
    with source.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def update_experiment_log(path: str | Path, row: dict[str, Any]) -> Path:
    """Insert or replace one run in the experiment log.

    Rows are keyed by the ``run`` column, so re-running the same command does
    not duplicate the table.

    Args:
        path: CSV path.
        row: Values for one run. Missing columns are written empty.

    Returns:
        The written path.
    """
    destination = Path(path)
    rows = read_experiment_log(destination)
    clean = {field: _format_cell(row.get(field, "")) for field in EXPERIMENT_FIELDS}
    for index, existing in enumerate(rows):
        if existing.get("run") == clean["run"]:
            rows[index] = clean
            break
    else:
        rows.append(clean)

    ensure_dir(destination.parent)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return destination


def _format_cell(value: Any) -> str:
    """Format a CSV cell without scientific surprises for normal numbers."""
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.6g}"
    return str(value)


def write_json(path: str | Path, data: Any) -> Path:
    """Write JSON with a trailing newline and created parent folders."""
    destination = Path(path)
    ensure_dir(destination.parent)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)
        handle.write("\n")
    return destination


def read_json(path: str | Path) -> Any:
    """Read a JSON document."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
