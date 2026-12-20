"""Training engine for epoch execution, evaluation, checkpointing, and fitting."""

from __future__ import annotations

import csv
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from labkit import auto_batch_size, peak_memory_gb, resolve_precision
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class EpochMetrics:
    """Loss, accuracy, duration, sample count, and step count for one epoch."""

    loss: float
    accuracy: float
    seconds: float
    samples: int
    steps: int


@dataclass
class FitResult:
    """Training history and best validation checkpoint summary from fit."""

    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_accuracy: float = 0.0
    seconds: float = 0.0
    stopped_early: bool = False


def amp_enabled(device: torch.device, requested: bool) -> bool:
    """Return True only when mixed precision is requested on CUDA."""
    return bool(requested and device.type == "cuda")


def make_grad_scaler(
    device: torch.device,
    requested: bool = True,
    precision: str = "auto",
) -> torch.amp.GradScaler:
    """Create a CUDA gradient scaler when mixed precision is active."""
    if not amp_enabled(device, requested):
        return torch.amp.GradScaler("cuda", enabled=False)
    return resolve_precision(precision, device).grad_scaler()


def _autocast(device: torch.device, enabled: bool, precision: str = "auto") -> Any:
    mode = precision if enabled else "fp32"
    return resolve_precision(mode, device).autocast()


def set_train_mode(model: nn.Module) -> None:
    """Enable training mode while keeping frozen layers such as BatchNorm in eval mode."""
    model.train()
    for module in model.modules():
        own = list(module.parameters(recurse=False))
        if own and not any(param.requires_grad for param in own):
            module.eval()


def _move_batch(
    images: torch.Tensor, labels: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return images.to(device, non_blocking=non_blocking), labels.to(
        device, non_blocking=non_blocking
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    scaler: torch.amp.GradScaler | None = None,
    use_amp: bool = True,
    max_steps: int | None = None,
    grad_clip: float | None = None,
    accumulation_steps: int = 1,
) -> EpochMetrics:
    """Run one training epoch over loader with optional mixed precision and accumulation."""
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be positive")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    scaler = scaler or make_grad_scaler(device, use_amp)
    enabled = amp_enabled(device, use_amp)
    set_train_mode(model)

    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    seen = 0
    steps = 0
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)

    for batch_index, (images, labels) in enumerate(loader):
        images, labels = _move_batch(images, labels, device)
        with _autocast(device, enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        # Normalize loss across accumulated microbatches.
        scaler.scale(loss / accumulation_steps).backward()

        should_step = (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == num_batches
        if should_step:
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        batch_size = int(labels.size(0))
        total_loss += loss.detach().to(torch.float64) * batch_size
        correct += (logits.detach().argmax(dim=1) == labels).sum()
        seen += batch_size
        steps += 1
        if max_steps is not None and steps >= max_steps:
            break

    return EpochMetrics(
        loss=float(total_loss.item()) / max(seen, 1),
        accuracy=int(correct.item()) / max(seen, 1),
        seconds=time.perf_counter() - started,
        samples=seen,
        steps=steps,
    )


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool = True,
    return_predictions: bool = False,
) -> tuple[EpochMetrics, torch.Tensor | None, torch.Tensor | None]:
    """Evaluate model over loader without tracking gradients."""
    enabled = amp_enabled(device, use_amp)
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    seen = 0
    steps = 0
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    started = time.perf_counter()

    for images, labels in loader:
        images, labels = _move_batch(images, labels, device)
        with _autocast(device, enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        preds = logits.argmax(dim=1)
        batch_size = int(labels.size(0))
        total_loss += loss.detach().to(torch.float64) * batch_size
        correct += (preds == labels).sum()
        seen += batch_size
        steps += 1
        if return_predictions:
            all_preds.append(preds.detach().cpu())
            all_targets.append(labels.detach().cpu())

    metrics = EpochMetrics(
        loss=float(total_loss.item()) / max(seen, 1),
        accuracy=int(correct.item()) / max(seen, 1),
        seconds=time.perf_counter() - started,
        samples=seen,
        steps=steps,
    )
    if not return_predictions:
        return metrics, None, None
    return metrics, torch.cat(all_preds), torch.cat(all_targets)


def trial_step(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool = True,
) -> float:
    """Run one forward and backward pass without updating weights for memory probing."""
    set_train_mode(model)
    model.zero_grad(set_to_none=True)
    images, labels = next(iter(loader))
    images, labels = _move_batch(images, labels, device)
    with _autocast(device, amp_enabled(device, use_amp)):
        loss = criterion(model(images), labels)
    loss.backward()
    model.zero_grad(set_to_none=True)
    return float(loss.detach().item())


def probe_batch_size(
    trial: Callable[[int], Any],
    start: int = 32,
    min_batch: int = 1,
) -> tuple[int, Any | None]:
    """Halve the batch size on CUDA OOM errors until trial succeeds or fails at min_batch."""
    batch, result = auto_batch_size(trial, start=start, min_batch=min_batch)
    if result is None:
        logger.error("Batch size probe failed down to %d images", min_batch)
    return batch, result


def _state_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    epoch: int,
    val_loss: float,
    val_accuracy: float,
    class_names: list[str] | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Save CPU weights and run metadata to a checkpoint file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": _state_on_cpu(model),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "val_accuracy": float(val_accuracy),
        "class_names": list(class_names or []),
        "config": config or {},
    }
    torch.save(payload, destination)
    logger.info("Saved checkpoint to %s", destination)
    return destination


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a checkpoint safely using weights_only mode."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"{path} is not a cnnlab checkpoint")
    if model is not None:
        model.load_state_dict(payload["model_state"])
    return payload


def write_history_csv(path: str | Path, history: list[dict[str, float]]) -> Path:
    """Write epoch training metrics to history.csv."""
    if not history:
        raise ValueError("history is empty")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return destination


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader[Any]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    epochs: int,
    run_dir: str | Path | None = None,
    scheduler: Any | None = None,
    early_stopping_patience: int = 0,
    use_amp: bool = True,
    max_steps: int | None = None,
    accumulation_steps: int = 1,
    grad_clip: float | None = 1.0,
    class_names: list[str] | None = None,
    config: dict[str, Any] | None = None,
) -> FitResult:
    """Train a model across epochs, track best validation loss, and save artifacts."""
    if "train" not in loaders or "val" not in loaders:
        raise KeyError("loaders must contain 'train' and 'val'")
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)

    scaler = make_grad_scaler(device, use_amp)
    result = FitResult()
    best_state = _state_on_cpu(model)
    bad_epochs = 0
    started = time.perf_counter()
    model.to(device)

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(
            model,
            loaders["train"],
            criterion,
            optimizer,
            device,
            scaler=scaler,
            use_amp=use_amp,
            max_steps=max_steps,
            grad_clip=grad_clip,
            accumulation_steps=accumulation_steps,
        )
        va, _, _ = evaluate(model, loaders["val"], criterion, device, use_amp=use_amp)
        lr = float(optimizer.param_groups[0]["lr"])
        result.history.append(
            {
                "epoch": epoch,
                "train_loss": round(tr.loss, 6),
                "train_accuracy": round(tr.accuracy, 6),
                "val_loss": round(va.loss, 6),
                "val_accuracy": round(va.accuracy, 6),
                "lr": lr,
                "train_seconds": round(tr.seconds, 3),
                "val_seconds": round(va.seconds, 3),
            }
        )
        logger.info(
            "epoch %d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f | lr %.2e",
            epoch,
            epochs,
            tr.loss,
            tr.accuracy,
            va.loss,
            va.accuracy,
            lr,
        )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va.loss)
            else:
                scheduler.step()

        if va.loss < result.best_val_loss - 1e-9:
            result.best_val_loss = va.loss
            result.best_val_accuracy = va.accuracy
            result.best_epoch = epoch
            best_state = _state_on_cpu(model)
            bad_epochs = 0
            if run_dir is not None:
                save_checkpoint(
                    Path(run_dir) / "best.pt",
                    model,
                    epoch=epoch,
                    val_loss=va.loss,
                    val_accuracy=va.accuracy,
                    class_names=class_names,
                    config=config,
                )
        else:
            bad_epochs += 1
            if early_stopping_patience and bad_epochs >= early_stopping_patience:
                logger.info("Early stopping after %d bad epochs", bad_epochs)
                result.stopped_early = True
                break

    result.seconds = time.perf_counter() - started
    if result.best_epoch:
        model.load_state_dict(best_state)
        logger.info(
            "Restored best epoch %d (val loss %.4f)", result.best_epoch, result.best_val_loss
        )
    if run_dir is not None:
        write_history_csv(Path(run_dir) / "history.csv", result.history)
        save_checkpoint(
            Path(run_dir) / "final.pt",
            model,
            epoch=len(result.history),
            val_loss=result.best_val_loss,
            val_accuracy=result.best_val_accuracy,
            class_names=class_names,
            config=config,
        )
    logger.info("Peak GPU memory: %s GB", peak_memory_gb())
    return result


class EarlyStopper:
    """Track validation loss improvement and signal when patience is exhausted."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        if patience < 0:
            raise ValueError("patience must be zero or positive")
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Update with validation loss and return True when training should stop."""
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return bool(self.patience and self.bad_epochs >= self.patience)
