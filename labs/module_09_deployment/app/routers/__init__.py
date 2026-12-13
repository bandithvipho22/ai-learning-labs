"""HTTP routers for the image classifier service."""

from __future__ import annotations

from app.routers import health, predict

__all__ = ["health", "predict"]
