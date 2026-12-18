"""Mixed-precision selection that checks the hardware instead of assuming it.

Automatic mixed precision (AMP) runs most matrix maths in a 16-bit format and
keeps a float32 master copy of the weights. Two 16-bit formats exist:

* ``fp16`` - supported on every CUDA GPU with tensor cores; its narrow exponent
  range means small gradients can underflow, so a ``GradScaler`` is required.
* ``bf16`` - same exponent range as float32, so no scaler is needed. Supported
  on NVIDIA Ampere (compute capability 8.0) and newer, e.g. the RTX 1000 Ada
  (8.9).

``resolve_precision("auto", device)`` picks ``bf16`` when the GPU supports it,
``fp16`` on older CUDA GPUs and ``fp32`` on CPU / MPS. Nothing here is hard-coded
to a specific GPU model.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

PRECISIONS: tuple[str, ...] = ("auto", "fp32", "fp16", "bf16")
"""Accepted values for every ``--precision`` flag."""


@dataclass(frozen=True)
class Precision:
    """A resolved precision decision.

    Attributes:
        name: ``"fp32"``, ``"fp16"`` or ``"bf16"``.
        device_type: ``"cuda"``, ``"cpu"`` or ``"mps"``.
        dtype: The ``torch.dtype`` used inside autocast, or ``None`` for fp32.
        use_scaler: Whether a ``GradScaler`` is required (fp16 only).
    """

    name: str
    device_type: str
    dtype: Any
    use_scaler: bool

    @property
    def enabled(self) -> bool:
        """Return true when autocast is active."""
        return self.dtype is not None

    def autocast(self) -> contextlib.AbstractContextManager[Any]:
        """Return the matching ``torch.autocast`` context (a no-op for fp32)."""
        if not self.enabled:
            return contextlib.nullcontext()
        import torch

        return torch.autocast(device_type=self.device_type, dtype=self.dtype)

    def grad_scaler(self) -> Any:
        """Return a ``GradScaler`` that is enabled only for fp16."""
        import torch

        return torch.amp.GradScaler("cuda", enabled=self.use_scaler and self.device_type == "cuda")


def resolve_precision(requested: str | None, device: Any) -> Precision:
    """Choose a safe precision for ``device``.

    Args:
        requested: One of :data:`PRECISIONS` or ``None`` (same as ``"auto"``).
        device: ``torch.device`` or device string.

    Returns:
        A :class:`Precision`. Requests the hardware cannot honour fall back to a
        supported choice with a warning; they never crash.

    Raises:
        ValueError: If ``requested`` is not a known precision name.
    """
    import torch

    name = (requested or "auto").lower()
    if name not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {requested!r}")
    device_type = torch.device(device).type

    if device_type != "cuda":
        if name not in ("auto", "fp32"):
            logger.warning("%s autocast is only enabled on CUDA here; using fp32.", name)
        return Precision("fp32", device_type, None, False)

    bf16_ok = bool(torch.cuda.is_bf16_supported())
    if name == "auto":
        name = "bf16" if bf16_ok else "fp16"
    if name == "bf16" and not bf16_ok:
        logger.warning("This GPU does not support bf16; falling back to fp16.")
        name = "fp16"

    if name == "fp32":
        return Precision("fp32", device_type, None, False)
    if name == "bf16":
        return Precision("bf16", device_type, torch.bfloat16, False)
    return Precision("fp16", device_type, torch.float16, True)
