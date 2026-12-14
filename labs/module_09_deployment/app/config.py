"""Environment-driven settings for the service.

All values have safe defaults so ``uvicorn app.main:app`` works from the module
root after training. Override them in the shell or in your deployment platform.
The file ``.env.example`` documents the names; this project reads real
environment variables and does not silently load a ``.env`` file.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = MODULE_ROOT / "outputs" / "model"
DEFAULT_MAX_UPLOAD_MB = 5.0
DEFAULT_CONFIDENCE_THRESHOLD = 0.6


def _float_env(name: str, default: float) -> float:
    """Read a float environment variable and fall back on a bad value."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using %s", name, raw, default)
        return default


def _resolve_model_dir(explicit: str | Path | None) -> Path:
    """Resolve an explicit path, MODEL_DIR, MODEL_PATH or the default."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    for name in ("MODEL_DIR", "MODEL_PATH"):
        raw = os.environ.get(name)
        if raw and raw.strip():
            return Path(raw).expanduser().resolve()
    return DEFAULT_MODEL_DIR


@dataclass(frozen=True)
class Settings:
    """Runtime configuration for one application instance."""

    model_dir: Path
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    max_upload_mb: float = DEFAULT_MAX_UPLOAD_MB
    api_version: str = "1.0.0"
    log_level: str = "INFO"
    device: str = "auto"

    @property
    def max_upload_bytes(self) -> int:
        """Upload limit in bytes."""
        return int(self.max_upload_mb * 1024 * 1024)

    @classmethod
    def from_env(
        cls,
        model_dir: str | Path | None = None,
        confidence_threshold: float | None = None,
    ) -> Settings:
        """Build settings from the environment with optional overrides.

        Args:
            model_dir: Explicit model folder; wins over ``MODEL_DIR`` and
                ``MODEL_PATH``.
            confidence_threshold: Explicit threshold; wins over
                ``CONFIDENCE_THRESHOLD``.

        Returns:
            A validated settings object.

        Raises:
            ValueError: If a threshold or size is outside its valid range.
        """
        threshold = (
            float(confidence_threshold)
            if confidence_threshold is not None
            else _float_env("CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)
        )
        max_mb = _float_env("MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB)
        device = os.environ.get("DEVICE", "auto").strip().lower() or "auto"
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("CONFIDENCE_THRESHOLD must be between 0 and 1")
        if max_mb <= 0:
            raise ValueError("MAX_UPLOAD_MB must be positive")
        if device not in {"auto", "cpu", "cuda", "mps"}:
            raise ValueError("DEVICE must be auto, cpu, cuda or mps")
        return cls(
            model_dir=_resolve_model_dir(model_dir),
            confidence_threshold=threshold,
            max_upload_mb=max_mb,
            api_version=os.environ.get("API_VERSION", "1.0.0"),
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            device=device,
        )
