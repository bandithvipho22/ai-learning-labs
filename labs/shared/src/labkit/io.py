"""JSON, YAML and run-summary helpers."""

from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def save_json(path: str | Path, data: Any, indent: int = 2) -> Path:
    """Write ``data`` as UTF-8 JSON, creating parent folders.

    Args:
        path: Destination file path.
        data: JSON-serialisable object.
        indent: Pretty-print indentation.

    Returns:
        The path that was written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=indent, default=str)
        handle.write("\n")
    return destination


def load_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a YAML file and require a mapping at the top level.

    Args:
        path: YAML file path.

    Returns:
        Parsed dictionary (empty when the file is empty).

    Raises:
        ValueError: If the top level is not a mapping.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping at the top level")
    return data


def git_commit(short: bool = True) -> str | None:
    """Return the current git commit hash, or ``None`` outside a repository."""
    command = ["git", "rev-parse", "--short", "HEAD"] if short else ["git", "rev-parse", "HEAD"]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp with a trailing ``Z``."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def write_run_summary(
    run_dir: str | Path,
    *,
    device: str,
    gpu_name: str | None = None,
    peak_memory_gb: float | None = None,
    batch_size: int | None = None,
    image_size: int | None = None,
    epochs: int | None = None,
    seconds: float | None = None,
    metrics: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write the standard ``run_summary.json`` for a training run.

    Args:
        run_dir: Output folder for the run.
        device: Device string such as ``"cuda"`` or ``"cpu"``.
        gpu_name: GPU model name when one was used.
        peak_memory_gb: Peak allocated GPU memory.
        batch_size: Effective batch size.
        image_size: Input image size in pixels.
        epochs: Number of epochs completed.
        seconds: Wall-clock training time.
        metrics: Final validation and test metrics.
        config: The resolved configuration used for the run.
        extra: Additional JSON-serialisable fields.

    Returns:
        Path of the written ``run_summary.json``.
    """
    folder = Path(run_dir)
    folder.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "created_utc": utc_timestamp(),
        "device": device,
        "gpu_name": gpu_name,
        "peak_memory_gb": peak_memory_gb,
        "batch_size": batch_size,
        "image_size": image_size,
        "epochs": epochs,
        "seconds": seconds,
        "metrics": metrics or {},
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "config": config or {},
    }
    if extra:
        summary.update(extra)
    path = save_json(folder / "run_summary.json", summary)
    logger.info("Wrote run summary to %s", path)
    return path
