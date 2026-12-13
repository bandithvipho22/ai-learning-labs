"""A small, reusable training loop with the 8 GB contract built in."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from labkit import auto_batch_size, get_device, peak_memory_gb, set_seed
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
        device: Device string such as ``"cpu"`` or ``"cuda"``.
        peak_memory_gb: Peak allocated GPU memory, or ``None`` on CPU.
        epochs: Number of epochs completed.
    """

    history: list[dict[str, float]] = field(default_factory=list)
    seconds: float = 0.0
    train_loss: float = 0.0
    val_loss: float = 0.0
    val_accuracy: float = 0.0
    device: str = "cpu"
    peak_memory_gb: float | None = None
    epochs: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""
        return {
            "history": self.history,
            "seconds": self.seconds,
            "train_loss": self.train_loss,
            "val_loss": self.val_loss,
            "val_accuracy": self.val_accuracy,
            "device": self.device,
            "peak_memory_gb": self.peak_memory_gb,
            "epochs": self.epochs,
        }


def _resolve_device(device: str | torch.device | None) -> torch.device:
    """Return a concrete torch device."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    return get_device()


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: str | torch.device | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Measure mean cross-entropy and accuracy on a loader.

    Args:
        model: Model to evaluate.
        loader: Validation or test loader.
        device: Device to use; chosen automatically when omitted.
        max_batches: Optional limit, useful for smoke runs.

    Returns:
        ``(loss, accuracy)`` with accuracy in ``[0, 1]``.
    """
    target_device = _resolve_device(device)
    criterion = nn.CrossEntropyLoss()
    model.eval()
    model.to(target_device)
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    with torch.inference_mode():
        for index, (images, labels) in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            images = images.to(target_device)
            labels = labels.to(target_device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * labels.size(0)
            total_correct += int((logits.argmax(dim=1) == labels).sum().item())
            total_items += labels.size(0)
    if total_items == 0:
        raise ValueError("loader produced no batches")
    return total_loss / total_items, total_correct / total_items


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


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 3,
    learning_rate: float = 1e-3,
    device: str | torch.device | None = None,
    seed: int = 42,
    amp: bool = True,
    max_batches: int | None = None,
) -> TrainResult:
    """Train a classifier and report validation accuracy each epoch.

    Mixed precision and a gradient scaler are used only on CUDA. The loop works
    unchanged on CPU, where every lab has a smoke path.

    Args:
        model: Model to train.
        train_loader: Training batches.
        val_loader: Validation batches.
        epochs: Number of passes over the training data.
        learning_rate: Adam learning rate.
        device: Target device; chosen automatically when omitted.
        seed: Seed for reproducible shuffling and initialisation.
        amp: Enable CUDA mixed precision.
        max_batches: Optional per-epoch batch limit for smoke runs.

    Returns:
        A :class:`TrainResult`.

    Raises:
        ValueError: If ``epochs`` is not positive.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    set_seed(seed)
    target_device = _resolve_device(device)
    model.to(target_device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    use_amp = amp and target_device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history: list[dict[str, float]] = []
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for index, (images, labels) in enumerate(train_loader):
            if max_batches is not None and index >= max_batches:
                break
            images = images.to(target_device)
            labels = labels.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach().item()) * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / max(seen, 1)
        val_loss, val_accuracy = evaluate(model, val_loader, target_device, max_batches=max_batches)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_accuracy": round(val_accuracy, 5),
            }
        )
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
        device=str(target_device),
        peak_memory_gb=peak_memory_gb(),
        epochs=epochs,
    )
