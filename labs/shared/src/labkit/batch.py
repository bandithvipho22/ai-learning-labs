"""Batch-size helpers: out-of-memory back-off and gradient accumulation."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from typing import TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def is_out_of_memory_error(exc: BaseException) -> bool:
    """Return true when an exception looks like a CUDA out-of-memory error."""
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "out of memory" in message or "cuda error: out of memory" in message
    )


def auto_batch_size(
    try_batch: Callable[[int], T],
    start: int = 32,
    min_batch: int = 1,
    factor: int = 2,
) -> tuple[int, T | None]:
    """Run a trial step and halve the batch size on out-of-memory errors.

    Args:
        try_batch: Callable that performs one full step (forward, backward,
            optimiser) for the given batch size and returns any result.
        start: First batch size to try.
        min_batch: Smallest batch size that is still acceptable.
        factor: Divisor applied after each failure. Must be at least 2.

    Returns:
        Tuple ``(batch_size, result)``. Result is ``None`` when every attempt
        failed.

    Raises:
        ValueError: If the bounds are not sensible.
    """
    if start < 1 or min_batch < 1 or min_batch > start:
        raise ValueError("require 1 <= min_batch <= start")
    if factor < 2:
        raise ValueError("factor must be at least 2")

    batch = start
    while batch >= min_batch:
        try:
            result = try_batch(batch)
            logger.info("auto_batch_size selected batch size %d", batch)
            return batch, result
        except RuntimeError as exc:
            if not is_out_of_memory_error(exc):
                raise
            logger.warning("Out of memory at batch size %d; retrying smaller.", batch)
            _empty_cache()
            batch //= factor
    logger.error("auto_batch_size failed down to batch size %d", min_batch)
    return min_batch, None


def _empty_cache() -> None:
    """Release cached GPU blocks when torch is available."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def gradient_accumulation_steps(effective_batch: int, micro_batch: int) -> int:
    """Return how many micro-batches make one effective batch.

    Args:
        effective_batch: Batch size the optimiser should see per update.
        micro_batch: Batch size that fits in memory.

    Returns:
        Integer number of accumulation steps, at least 1.

    Raises:
        ValueError: If either value is not positive.
    """
    if effective_batch < 1 or micro_batch < 1:
        raise ValueError("batch sizes must be positive")
    return max(1, math.ceil(effective_batch / micro_batch))


def scale_loss(loss: T, accumulation_steps: int) -> T:
    """Divide a loss by the number of accumulation steps before backward."""
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    return loss / accumulation_steps
