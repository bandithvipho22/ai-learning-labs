"""A small, reusable training loop with hardware-checked mixed precision."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from labkit import (
    auto_batch_size,
    get_device,
    peak_memory_gb,
    reset_peak_memory,
    resolve_precision,
    set_seed,
)
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class TrainResult:
    """Everything a lab or run summary needs after training.

    Attributes:
        history: One dictionary per epoch with loss and validation accuracy.
        seconds: Wall-clock training time.
        train_loss: Final epoch's mean training loss.
        val_loss: Validation loss after the last epoch.
        val_accuracy: Validation accuracy after the last epoch.
        best_val_accuracy: Highest validation accuracy observed across epochs.
        device: Device string such as ``"cpu"`` or ``"cuda"``.
        precision: Resolved precision name (``"fp32"``, ``"fp16"`` or ``"bf16"``).
        peak_memory_gb: Peak allocated GPU memory, or ``None`` on CPU.
        epochs: Number of epochs completed.
    """

    history: list[dict[str, float]] = field(default_factory=list)
    seconds: float = 0.0
    train_loss: float = 0.0
    val_loss: float = 0.0
    val_accuracy: float = 0.0
    best_val_accuracy: float = 0.0
    device: str = "cpu"
    precision: str = "fp32"
    peak_memory_gb: float | None = None
    epochs: int = 0
    images_per_sec: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""
        return {
            "history": self.history,
            "seconds": self.seconds,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "best_val_accuracy": self.best_val_accuracy,
            "device": self.device,
            "precision": self.precision,
            "peak_memory_gb": self.peak_memory_gb,
            "epochs": self.epochs,
            "images_per_sec": self.images_per_sec,
        }


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Return a concrete torch device, falling back cleanly if unavailable."""
    return device if isinstance(device, torch.device) else get_device(device)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device | None = None,
    max_batches: int | None = None,
    precision: str | None = None,
) -> tuple[float, float]:
    """Measure mean cross-entropy and accuracy on a loader.

    Args:
        model: Model to evaluate.
        loader: Validation or test loader.
        device: Device to use; chosen automatically when omitted.
        max_batches: Optional limit, useful for smoke runs.
        precision: Optional precision (``"auto"``, ``"fp32"``, ``"fp16"``, ``"bf16"``).

    Returns:
        ``(loss, accuracy)`` with accuracy in ``[0, 1]``.
    """
    target_device = _resolve_device(device)
    non_blocking = target_device.type == "cuda"
    resolved_prec = resolve_precision(precision or "fp32", target_device)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    model.to(target_device)
    # Accumulate scalars on target_device so CUDA only synchronises once at the end.
    total_loss = torch.zeros((), device=target_device, dtype=torch.float64)
    total_correct = torch.zeros((), device=target_device, dtype=torch.int64)
    total_items = 0
    with torch.inference_mode(), resolved_prec.autocast():
        for index, (images, labels) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            images = images.to(target_device, non_blocking=non_blocking)
            labels = labels.to(target_device, non_blocking=non_blocking)
            logits = model(images)
            loss = criterion(logits, labels)
            batch_n = labels.size(0)
            total_loss += loss.detach().to(torch.float64) * batch_n
            total_correct += (logits.argmax(dim=1) == labels).sum()
            total_items += batch_n
    if total_items == 0:
        raise ValueError("loader produced no batches")
    return float(total_loss.item()) / total_items, float(total_correct.item()) / total_items


def predict_labels(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device | None = None,
) -> tuple[Any, Any]:
    """Return ``(y_true, y_pred)`` NumPy arrays for every item in ``loader``."""
    target_device = _resolve_device(device)
    non_blocking = target_device.type == "cuda"
    model.eval()
    model.to(target_device)
    truths: list[Any] = []
    predictions: list[Any] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(target_device, non_blocking=non_blocking))
            predictions.append(logits.argmax(dim=1).cpu())
            truths.append(labels.cpu())
    return torch.cat(truths).numpy(), torch.cat(predictions).numpy()


def probe_batch_size(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: str | torch.device | None = None,
    start: int = 32,
    min_batch: int = 4,
) -> int:
    """Find a batch size that fits, using :func:`labkit.auto_batch_size`.

    On CPU the starting size is returned immediately. On CUDA one forward and
    backward pass is tried; out-of-memory errors halve the batch.

    Args:
        model: Model that will be trained.
        images: Example images in NCHW form.
        labels: Example labels.
        device: Target device.
        start: First batch size to try.
        min_batch: Smallest acceptable batch size.

    Returns:
        A batch size that completed one training step.
    """
    target_device = _resolve_device(device)
    if target_device.type != "cuda":
        return start
    criterion = nn.CrossEntropyLoss()
    model.to(target_device)
    model.train()

    def attempt(batch_size: int) -> float:
        model.zero_grad(set_to_none=True)
        logits = model(images[:batch_size].to(target_device))
        loss = criterion(logits, labels[:batch_size].to(target_device))
        loss.backward()
        model.zero_grad(set_to_none=True)
        return float(loss.detach())

    batch_size, _ = auto_batch_size(
        attempt,
        start=min(start, len(images)),
        min_batch=min(min_batch, len(images)),
    )
    logger.info("Selected batch size %d after the memory probe", batch_size)
    return batch_size


def _train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    target_device: torch.device,
    resolved_prec: Any,
    scaler: Any,
    grad_clip: float | None,
    max_batches: int | None,
) -> tuple[float, int]:
    """Run one training epoch and return ``(mean_loss, samples_seen)``."""
    non_blocking = target_device.type == "cuda"
    model.train()
    running_loss = torch.zeros((), device=target_device, dtype=torch.float64)
    seen = 0
    for index, (images, labels) in enumerate(train_loader):
        if max_batches is not None and index >= max_batches:
            break
        images = images.to(target_device, non_blocking=non_blocking)
        labels = labels.to(target_device, non_blocking=non_blocking)
        optimizer.zero_grad(set_to_none=True)
        with resolved_prec.autocast():
            logits = model(images)
            loss = criterion(logits, labels)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        batch_n = labels.size(0)
        running_loss += loss.detach().to(torch.float64) * batch_n
        seen += batch_n
    return float(running_loss.item()) / max(seen, 1), seen


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 3,
    learning_rate: float = 1e-3,
    device: str | torch.device | None = None,
    seed: int = 42,
    amp: bool = True,
    precision: str | None = None,
    grad_clip: float | None = None,
    max_batches: int | None = None,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
    checkpoint_path: str | Path | None = None,
) -> TrainResult:
    """Train a classifier and report validation accuracy each epoch.

    Mixed precision is selected automatically from hardware capabilities when
    ``amp=True``: BF16 on Ampere/Ada+ GPUs (e.g. RTX 1000 Ada), FP16 with a
    ``GradScaler`` on older CUDA cards, and FP32 on CPU.

    Args:
        model: Model to train.
        train_loader: Training batches.
        val_loader: Validation batches.
        epochs: Number of passes over the training data.
        learning_rate: Adam learning rate.
        device: Target device; chosen automatically when omitted.
        seed: Seed for reproducible shuffling and initialisation.
        amp: Enable CUDA mixed precision when ``precision`` is omitted.
        precision: Explicit precision (``"auto"``, ``"fp32"``, ``"fp16"``, ``"bf16"``).
        grad_clip: Optional max L2 norm for gradient clipping.
        max_batches: Optional per-epoch batch limit for smoke runs.
        on_epoch: Optional callback receiving each epoch's metrics dict.
        checkpoint_path: Optional path to save the best ``state_dict`` checkpoint.

    Returns:
        A :class:`TrainResult`.

    Raises:
        ValueError: If ``epochs`` is not positive.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    set_seed(seed)
    target_device = _resolve_device(device)
    resolved_prec = resolve_precision("fp32" if not amp else (precision or "auto"), target_device)
    scaler = resolved_prec.grad_scaler()

    if target_device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        reset_peak_memory()

    model.to(target_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[dict[str, float]] = []
    best_acc = -1.0
    total_seen = 0
    ckpt_dest = Path(checkpoint_path) if checkpoint_path else None
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        train_loss, seen = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            target_device,
            resolved_prec,
            scaler,
            grad_clip,
            max_batches,
        )
        total_seen += seen
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            target_device,
            max_batches=max_batches,
            precision=resolved_prec.name,
        )
        row = {
            "epoch": float(epoch),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_loss, 5),
            "val_accuracy": round(val_accuracy, 5),
        }
        history.append(row)
        if val_accuracy >= best_acc:
            best_acc = val_accuracy
            if ckpt_dest is not None:
                ckpt_dest.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_accuracy": round(val_accuracy, 5),
                        "val_loss": round(val_loss, 5),
                        "precision": resolved_prec.name,
                    },
                    ckpt_dest,
                )
        if on_epoch is not None:
            on_epoch(row)
        logger.info(
            "epoch %d/%d train_loss=%.4f val_loss=%.4f val_acc=%.3f",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_accuracy,
        )

    seconds = time.perf_counter() - start
    return TrainResult(
        history=history,
        seconds=round(seconds, 3),
        train_loss=round(history[-1]["train_loss"], 5),
        val_loss=round(history[-1]["val_loss"], 5),
        val_accuracy=round(history[-1]["val_accuracy"], 5),
        best_val_accuracy=round(max(best_acc, 0.0), 5),
        device=str(target_device),
        precision=resolved_prec.name,
        peak_memory_gb=peak_memory_gb(),
        epochs=epochs,
        images_per_sec=round(total_seen / max(seconds, 1e-9), 1),
    )
