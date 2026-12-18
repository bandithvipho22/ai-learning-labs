"""Reusable training engine: one epoch, evaluation, checkpointing and fit.

The four-step learning loop is explicit in :func:`train_one_epoch`:

1. forward pass -> logits,
2. loss -> how wrong,
3. backward pass -> gradients,
4. optimiser update -> new weights.

Mixed precision is enabled only on CUDA. CPU runs use full float32 so they are
easy to debug. Out-of-memory back-off is provided by
:func:`probe_batch_size`, a thin wrapper around ``labkit.auto_batch_size``.
"""

from __future__ import annotations

import copy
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
    """Aggregated loss, accuracy and timing for one epoch.

    Attributes:
        loss: Mean loss per sample.
        accuracy: Fraction of correct predictions in ``[0, 1]``.
        seconds: Wall-clock duration.
        samples: Number of images seen.
        steps: Number of micro-batches processed.
    """

    loss: float
    accuracy: float
    seconds: float
    samples: int
    steps: int


@dataclass
class FitResult:
    """Everything a caller needs after :func:`fit`.

    Attributes:
        history: One dictionary per epoch.
        best_epoch: One-based epoch with the lowest validation loss.
        best_val_loss: Validation loss at ``best_epoch``.
        best_val_accuracy: Validation accuracy at ``best_epoch``.
        seconds: Total training time.
        stopped_early: Whether early stopping ended the run.
    """

    history: list[dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    best_val_accuracy: float = 0.0
    seconds: float = 0.0
    stopped_early: bool = False


def amp_enabled(device: torch.device, requested: bool) -> bool:
    """Return true only when mixed precision is both requested and possible."""
    return bool(requested and device.type == "cuda")


def make_grad_scaler(
    device: torch.device,
    requested: bool = True,
    precision: str = "auto",
) -> torch.amp.GradScaler:
    """Create a CUDA gradient scaler (active only for fp16, disabled for bf16/cpu)."""
    if not amp_enabled(device, requested):
        return torch.amp.GradScaler("cuda", enabled=False)
    return resolve_precision(precision, device).grad_scaler()


def _autocast(device: torch.device, enabled: bool, precision: str = "auto") -> Any:
    if not enabled:
        return resolve_precision("fp32", device).autocast()
    return resolve_precision(precision, device).autocast()


def set_train_mode(model: nn.Module) -> None:
    """Put trainable layers in training mode and keep frozen BatchNorm frozen.

    A frozen backbone must keep its running mean and variance. Calling
    ``model.train()`` alone would update them, so modules whose own parameters
    all have ``requires_grad=False`` are switched back to evaluation mode.
    """
    model.train()
    for module in model.modules():
        own = list(module.parameters(recurse=False))
        if own and not any(parameter.requires_grad for parameter in own):
            module.eval()


def _move_batch(
    images: torch.Tensor, labels: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    non_blocking = device.type == "cuda"
    return (
        images.to(device, non_blocking=non_blocking),
        labels.to(device, non_blocking=non_blocking),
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
    """Train for one full pass over ``loader``.

    Args:
        model: Network to train.
        loader: Training DataLoader.
        criterion: Loss function such as ``CrossEntropyLoss``.
        optimizer: Parameter update rule.
        device: CPU or CUDA device.
        scaler: Gradient scaler from :func:`make_grad_scaler`. Created when
            omitted.
        use_amp: Enable CUDA mixed precision.
        max_steps: Stop after this many micro-batches (smoke runs).
        grad_clip: Maximum global gradient norm.
        accumulation_steps: Micro-batches per optimiser update.

    Returns:
        Aggregated :class:`EpochMetrics`.
    """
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
        # Scale so several micro-batches have the same update as one big batch.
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

    seconds = time.perf_counter() - started
    return EpochMetrics(
        loss=float(total_loss.item()) / max(seen, 1),
        accuracy=int(correct.item()) / max(seen, 1),
        seconds=seconds,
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
    """Evaluate a model without updating it.

    Args:
        model: Network to evaluate.
        loader: Validation or test DataLoader.
        criterion: Loss function.
        device: CPU or CUDA device.
        use_amp: Enable CUDA mixed precision.
        return_predictions: Also return predictions and targets.

    Returns:
        ``(metrics, predictions, targets)``. The last two are ``None`` unless
        ``return_predictions`` is true.
    """
    enabled = amp_enabled(device, use_amp)
    model.eval()
    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    seen = 0
    steps = 0
    all_predictions: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    started = time.perf_counter()
    for images, labels in loader:
        images, labels = _move_batch(images, labels, device)
        with _autocast(device, enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)
        batch_size = int(labels.size(0))
        total_loss += loss.detach().to(torch.float64) * batch_size
        correct += (predictions == labels).sum()
        seen += batch_size
        steps += 1
        if return_predictions:
            all_predictions.append(predictions.detach().cpu())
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
    return metrics, torch.cat(all_predictions), torch.cat(all_targets)


def trial_step(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    *,
    use_amp: bool = True,
) -> float:
    """Run one forward/backward step without touching the weights.

    This is the callback used for batch-size probing. Gradients are computed (so
    activation memory is realistic) then discarded.

    Args:
        model: Network under test.
        loader: Loader built at the candidate batch size.
        criterion: Loss function.
        device: Compute device.
        use_amp: Enable CUDA mixed precision.

    Returns:
        The scalar loss for logging.
    """
    set_train_mode(model)
    model.zero_grad(set_to_none=True)
    images, labels = next(iter(loader))
    images, labels = _move_batch(images, labels, device)
    with _autocast(device, amp_enabled(device, use_amp)):
        logits = model(images)
        loss = criterion(logits, labels)
    loss.backward()
    model.zero_grad(set_to_none=True)
    return float(loss.detach().item())


def probe_batch_size(
    trial: Callable[[int], Any],
    start: int = 32,
    min_batch: int = 1,
) -> tuple[int, Any | None]:
    """Halve the batch size on CUDA out-of-memory errors.

    Args:
        trial: Callable that performs one full step for a candidate batch size.
        start: First batch size to try.
        min_batch: Smallest acceptable batch size.

    Returns:
        ``(batch_size, result)``; result is ``None`` when every attempt failed.
    """
    batch, result = auto_batch_size(trial, start=start, min_batch=min_batch)
    if result is None:
        logger.error("Batch-size probe failed down to %d images", min_batch)
    return batch, result


def _state_on_cpu(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy model weights to CPU so a best checkpoint costs no GPU memory."""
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
    """Save a model state dict with enough metadata to rebuild it.

    Args:
        path: Destination ``.pt`` file.
        model: Model to save.
        epoch: One-based epoch number.
        val_loss: Validation loss at this epoch.
        val_accuracy: Validation accuracy at this epoch.
        class_names: Class order used by the output layer.
        config: Resolved run configuration.

    Returns:
        The written path.
    """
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
    """Load a checkpoint with ``weights_only=True``.

    The checkpoint contains only tensors and plain Python values, so the safe
    loader is sufficient. This prevents arbitrary code execution from an
    untrusted ``.pt`` file.

    Args:
        path: Checkpoint path.
        model: Optional model that receives the saved weights.
        map_location: Device mapping for the tensors.

    Returns:
        The checkpoint dictionary.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"{path} is not a cnnlab checkpoint")
    if model is not None:
        model.load_state_dict(payload["model_state"])
    return payload


def write_history_csv(path: str | Path, history: list[dict[str, float]]) -> Path:
    """Write the epoch history as ``history.csv``.

    Args:
        path: Destination CSV.
        history: One dictionary per epoch.

    Returns:
        The written path.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        raise ValueError("history is empty")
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
    """Train for up to ``epochs`` epochs and keep the best validation weights.

    The loop supports ReduceLROnPlateau/Cosine schedules, early stopping,
    checkpointing, gradient accumulation and CUDA mixed precision.

    Args:
        model: Network to train.
        loaders: Mapping with at least ``train`` and ``val`` DataLoaders.
        criterion: Loss function.
        optimizer: Parameter update rule.
        device: Compute device.
        epochs: Maximum epoch count.
        run_dir: Optional folder for ``best.pt`` and ``history.csv``.
        scheduler: Optional learning-rate scheduler.
        early_stopping_patience: Bad epochs before stopping; ``0`` disables.
        use_amp: Enable CUDA mixed precision.
        max_steps: Cap on micro-batches per epoch.
        accumulation_steps: Micro-batches per optimiser step.
        grad_clip: Global gradient-norm clip.
        class_names: Class order stored in checkpoints.
        config: Configuration stored in checkpoints.

    Returns:
        A :class:`FitResult` with the full history and best epoch.

    Raises:
        KeyError: When the loaders mapping lacks train or val.
    """
    if "train" not in loaders or "val" not in loaders:
        raise KeyError("loaders must contain 'train' and 'val'")
    if run_dir is not None:
        Path(run_dir).mkdir(parents=True, exist_ok=True)
    scaler = make_grad_scaler(device, use_amp)
    result = FitResult()
    best_state = copy.deepcopy(_state_on_cpu(model))
    bad_epochs = 0
    started = time.perf_counter()
    model.to(device)

    for epoch in range(1, epochs + 1):
        train_metrics = train_one_epoch(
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
        val_metrics, _, _ = evaluate(model, loaders["val"], criterion, device, use_amp=use_amp)
        lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "train_loss": round(train_metrics.loss, 6),
            "train_accuracy": round(train_metrics.accuracy, 6),
            "val_loss": round(val_metrics.loss, 6),
            "val_accuracy": round(val_metrics.accuracy, 6),
            "lr": lr,
            "train_seconds": round(train_metrics.seconds, 3),
            "val_seconds": round(val_metrics.seconds, 3),
        }
        result.history.append(row)
        logger.info(
            "epoch %d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f | lr %.2e",
            epoch,
            epochs,
            train_metrics.loss,
            train_metrics.accuracy,
            val_metrics.loss,
            val_metrics.accuracy,
            lr,
        )

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics.loss)
            else:
                scheduler.step()

        improved = val_metrics.loss < result.best_val_loss - 1e-9
        if improved:
            result.best_val_loss = val_metrics.loss
            result.best_val_accuracy = val_metrics.accuracy
            result.best_epoch = epoch
            best_state = copy.deepcopy(_state_on_cpu(model))
            bad_epochs = 0
            if run_dir is not None:
                save_checkpoint(
                    Path(run_dir) / "best.pt",
                    model,
                    epoch=epoch,
                    val_loss=val_metrics.loss,
                    val_accuracy=val_metrics.accuracy,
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
    """Small helper that tracks the best validation loss and patience.

    Args:
        patience: Number of bad epochs to tolerate. ``0`` disables stopping.
        min_delta: Minimum improvement that counts as progress.
    """

    def __init__(self, patience: int = 5, min_delta: float = 1e-4) -> None:
        if patience < 0:
            raise ValueError("patience must be zero or positive")
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        """Update with a validation loss and return whether training should stop."""
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return bool(self.patience and self.bad_epochs >= self.patience)
