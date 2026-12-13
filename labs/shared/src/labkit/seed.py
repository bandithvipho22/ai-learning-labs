"""Reproducible random seeds.

A fixed seed makes a run repeatable, but it does not make every GPU operation
bit-for-bit identical. The docstrings explain what is and is not guaranteed.
"""

from __future__ import annotations

import logging
import os
import random
from typing import Any

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42, deterministic: bool = True) -> int:
    """Seed Python, NumPy and PyTorch.

    Args:
        seed: Non-negative integer seed.
        deterministic: When true, ask PyTorch for deterministic kernels and
            disable the cuDNN benchmark. Some operations may then be slower or
            raise if no deterministic implementation exists.

    Returns:
        The seed that was set, so callers can log it.

    Note:
        ``PYTHONHASHSEED`` must be set before the interpreter starts to fully
        control hash ordering; this function cannot change it at runtime.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")

    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        logger.warning("NumPy is not installed; skipped NumPy seeding.")

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        logger.info("PyTorch is not installed; skipped torch seeding.")

    return seed


def seed_worker(worker_id: int) -> None:
    """Initialise one DataLoader worker deterministically.

    Pass ``worker_init_fn=seed_worker`` and a seeded ``generator`` to a
    DataLoader to keep worker-side augmentation repeatable.
    """
    import torch

    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed + worker_id)
    try:
        import numpy as np

        np.random.seed(worker_seed + worker_id)
    except ImportError:  # pragma: no cover
        pass


def make_generator(seed: int = 42) -> Any:
    """Return a seeded ``torch.Generator`` for DataLoader shuffling."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
