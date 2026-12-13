"""Choose a compute device and describe the machine.

Device order is CUDA, then Apple MPS, then CPU, matching the course hardware
contract: every lab runs on one 8 GB GPU and also on a CPU-only laptop.
"""

from __future__ import annotations

import logging
import platform
import sys
from typing import Any

logger = logging.getLogger(__name__)


def _torch() -> Any:
    """Import torch lazily so ``import labkit`` stays lightweight."""
    import torch

    return torch


def get_device(prefer: str | None = None) -> Any:
    """Return the best available ``torch.device``.

    Args:
        prefer: Optional device override such as ``"cpu"``, ``"cuda"`` or
            ``"mps"``. The request is honoured only when the device exists.

    Returns:
        A ``torch.device`` object. Falls back to CPU when torch is missing.
    """
    try:
        torch = _torch()
    except ImportError:  # pragma: no cover - exercised only without torch
        logger.warning("PyTorch is not installed; returning the string 'cpu'.")
        return "cpu"

    if prefer:
        requested = prefer.lower()
        if requested.startswith("cuda") and torch.cuda.is_available():
            return torch.device(requested)
        if (
            requested == "mps"
            and getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        ):
            return torch.device("mps")
        if requested == "cpu":
            return torch.device("cpu")
        logger.warning("Requested device %r is unavailable; falling back.", prefer)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_hardware() -> dict[str, Any]:
    """Collect a plain dictionary of hardware and software facts.

    Returns:
        Dictionary with Python, platform, torch, CUDA and MPS information.
        Values are JSON-serialisable so they can be written to a run summary.
    """
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": None,
        "cuda_available": False,
        "cuda_version": None,
        "gpu_name": None,
        "gpu_total_memory_gb": None,
        "mps_available": False,
        "device": "cpu",
    }
    try:
        torch = _torch()
    except ImportError:
        logger.warning("PyTorch is not installed; hardware report is partial.")
        return info

    info["torch"] = torch.__version__
    info["cuda_available"] = torch.cuda.is_available()
    info["cuda_version"] = torch.version.cuda
    info["mps_available"] = bool(
        getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    )
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory
        info["gpu_total_memory_gb"] = round(total / (1024**3), 2)
    info["device"] = str(get_device())
    return info


def format_hardware(info: dict[str, Any] | None = None) -> str:
    """Return a short human-readable hardware summary.

    Args:
        info: Optional output of :func:`describe_hardware`.

    Returns:
        A multi-line string suitable for logs and README examples.
    """
    info = info or describe_hardware()
    lines = [
        f"Python       : {info['python']}",
        f"Platform     : {info['platform']}",
        f"PyTorch      : {info['torch'] or 'not installed'}",
        f"Device       : {info['device']}",
        f"CUDA         : {'yes' if info['cuda_available'] else 'no'}",
        f"GPU          : {info['gpu_name'] or 'none'}",
        f"GPU memory   : {info['gpu_total_memory_gb'] or 'n/a'} GB",
        f"Apple MPS    : {'yes' if info['mps_available'] else 'no'}",
    ]
    return "\n".join(lines)
