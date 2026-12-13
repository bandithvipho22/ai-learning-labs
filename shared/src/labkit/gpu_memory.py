"""GPU memory reporting and the 8 GB simulation flag.

The course budget is: peak allocated GPU memory at or below 6.5 GB on an 8 GB
card, so the operating system and display still have room. Authors with larger
cards can call :func:`simulate_memory_limit` to make PyTorch behave like an
8 GB device.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

BYTES_PER_GB = 1024**3


def _torch() -> Any:
    import torch

    return torch


def log_gpu_memory(tag: str = "") -> float | None:
    """Log currently allocated and reserved GPU memory.

    Args:
        tag: Short label shown in the log line.

    Returns:
        Allocated gigabytes, or ``None`` when CUDA is unavailable.
    """
    try:
        torch = _torch()
    except ImportError:
        return None
    if not torch.cuda.is_available():
        logger.info("GPU memory %s: no CUDA device", tag)
        return None

    allocated = torch.cuda.memory_allocated() / BYTES_PER_GB
    reserved = torch.cuda.memory_reserved() / BYTES_PER_GB
    logger.info(
        "GPU memory %s: allocated %.3f GB, reserved %.3f GB",
        tag,
        allocated,
        reserved,
    )
    return allocated


def peak_memory_gb(reset: bool = False) -> float | None:
    """Return the peak allocated GPU memory in gigabytes.

    Args:
        reset: When true, reset the peak counter after reading it.

    Returns:
        Peak gigabytes, or ``None`` when CUDA is unavailable.
    """
    try:
        torch = _torch()
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None

    peak = torch.cuda.max_memory_allocated() / BYTES_PER_GB
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return round(peak, 3)


def reset_peak_memory() -> None:
    """Reset the CUDA peak memory statistics if CUDA is available."""
    try:
        torch = _torch()
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def simulate_memory_limit(gb: float = 8.0) -> float | None:
    """Cap this process to a fraction of the visible GPU memory.

    PyTorch expresses the cap as a fraction of total device memory. On a card
    smaller than ``gb`` the fraction is clamped to 1.0, because a process cannot
    use more memory than the card has.

    Args:
        gb: Limit in gigabytes. Use ``8.0`` to imitate an 8 GB card.

    Returns:
        The fraction applied, or ``None`` when CUDA is unavailable.
    """
    if gb <= 0:
        raise ValueError("gb must be positive")
    try:
        torch = _torch()
    except ImportError:
        logger.warning("PyTorch is not installed; cannot simulate a memory limit.")
        return None
    if not torch.cuda.is_available():
        logger.warning("No CUDA device; --simulate-8gb has no effect.")
        return None

    total_gb = torch.cuda.get_device_properties(0).total_memory / BYTES_PER_GB
    fraction = min(1.0, gb / total_gb)
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    if gb > total_gb:
        logger.warning(
            "Requested %.1f GB but the GPU has %.1f GB; cap set to 100%%.",
            gb,
            total_gb,
        )
    else:
        logger.info("Simulating a %.1f GB GPU (fraction %.3f).", gb, fraction)
    return fraction


def memory_summary() -> dict[str, float | str | None]:
    """Return a JSON-friendly memory summary for a run report."""
    try:
        torch = _torch()
    except ImportError:
        return {"device": "cpu", "peak_gb": None, "total_gb": None, "name": None}
    if not torch.cuda.is_available():
        return {"device": "cpu", "peak_gb": None, "total_gb": None, "name": None}
    props = torch.cuda.get_device_properties(0)
    return {
        "device": "cuda",
        "peak_gb": peak_memory_gb(),
        "total_gb": round(props.total_memory / BYTES_PER_GB, 2),
        "name": props.name,
    }
