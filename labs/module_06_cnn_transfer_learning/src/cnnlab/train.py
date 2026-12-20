"""End to end training pipeline tying config, data, model, engine, and reporting."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from labkit import (
    describe_hardware,
    get_device,
    gradient_accumulation_steps,
    peak_memory_gb,
    set_seed,
    simulate_memory_limit,
    write_run_summary,
)
from labkit.gpu_memory import reset_peak_memory

from cnnlab import data as data_module
from cnnlab import engine, models, viz
from cnnlab.config import RunConfig, load_config, smoke_override, with_overrides

logger = logging.getLogger(__name__)


def build_model_for(config: RunConfig, bundle: data_module.DatasetBundle) -> nn.Module:
    """Build the configured model sized to the dataset bundle."""
    return models.build_model(
        config.model,
        num_classes=bundle.num_classes,
        image_size=config.data.image_size,
    )


def _probe_or_keep_batch(
    config: RunConfig,
    bundle: data_module.DatasetBundle,
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
) -> int:
    start = config.train.batch_size
    workers = data_module.resolve_num_workers(config.data)
    pin = device.type == "cuda"

    def trial(batch_size: int) -> float:
        loader = data_module.make_loader(
            bundle.train,
            batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=pin,
            seed=config.train.seed,
        )
        return engine.trial_step(model, loader, criterion, device, use_amp=config.train.amp)

    batch, result = engine.probe_batch_size(trial, start=start, min_batch=1)
    if result is None:
        raise RuntimeError("Even batch size 1 ran out of memory; reduce image_size or model size.")
    if batch < start:
        logger.warning("Batch size reduced from %d to %d to fit in memory", start, batch)
    return batch


def run_training(
    config: RunConfig,
    *,
    device: str | None = None,
    simulate_8gb: bool = False,
    init_checkpoint: str | Path | None = None,
    write_plots: bool = True,
    write_summary: bool = True,
) -> dict[str, Any]:
    """Run training and test evaluation for a validated RunConfig."""
    started = time.perf_counter()
    set_seed(config.train.seed)
    chosen = get_device(device)
    if simulate_8gb:
        simulate_memory_limit(8.0)
    reset_peak_memory()
    hardware = describe_hardware()
    logger.info("Device: %s | GPU: %s", chosen, hardware.get("gpu_name"))

    bundle = data_module.build_datasets(
        config.data,
        model_name=config.model.name,
        pretrained=config.model.pretrained,
    )
    model = build_model_for(config, bundle)
    if init_checkpoint is not None:
        engine.load_checkpoint(init_checkpoint, model)
        logger.info("Initialized weights from %s", init_checkpoint)

    criterion = nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)
    optimizer = models.build_optimizer(
        model,
        config.train.optimizer,
        lr=config.train.lr,
        weight_decay=config.train.weight_decay,
        momentum=config.train.momentum,
        backbone_lr=config.train.backbone_lr,
    )
    scheduler = models.build_scheduler(
        optimizer,
        config.train.scheduler,
        epochs=config.train.epochs,
        patience=config.train.scheduler_patience,
    )
    # Move before probing so activation memory is measured on the target device.
    model.to(chosen)

    micro_batch = (
        _probe_or_keep_batch(config, bundle, model, criterion, chosen)
        if config.train.auto_batch
        else config.train.batch_size
    )
    accumulation = gradient_accumulation_steps(config.train.batch_size, micro_batch)
    if accumulation > 1:
        logger.info(
            "Effective batch %d = %d x %d", config.train.batch_size, micro_batch, accumulation
        )

    loaders = data_module.make_loaders(
        bundle,
        micro_batch,
        num_workers=data_module.resolve_num_workers(config.data),
        pin_memory=chosen.type == "cuda",
        seed=config.train.seed,
    )
    run_dir = Path(config.train.output_dir) / config.train.run_name
    fit_result = engine.fit(
        model,
        loaders,
        criterion,
        optimizer,
        chosen,
        epochs=config.train.epochs,
        run_dir=run_dir if write_summary else None,
        scheduler=scheduler,
        early_stopping_patience=config.train.early_stopping_patience,
        use_amp=config.train.amp,
        max_steps=config.train.max_steps,
        accumulation_steps=accumulation,
        grad_clip=config.train.grad_clip,
        class_names=bundle.class_names,
        config=config.to_dict(),
    )

    test_metrics, predictions, targets = engine.evaluate(
        model, loaders["test"], criterion, chosen, use_amp=config.train.amp, return_predictions=True
    )
    assert predictions is not None and targets is not None
    peak = peak_memory_gb()
    seconds = round(time.perf_counter() - started, 3)
    metrics = {
        "best_val_loss": round(fit_result.best_val_loss, 6),
        "best_val_accuracy": round(fit_result.best_val_accuracy, 6),
        "test_loss": round(test_metrics.loss, 6),
        "test_accuracy": round(test_metrics.accuracy, 6),
        "best_epoch": fit_result.best_epoch,
    }
    trainable_params = models.count_trainable_parameters(model)
    total_params = models.count_parameters(model)
    extra = {
        "run_name": config.run_name,
        "source": bundle.source,
        "class_names": bundle.class_names,
        "train_images": len(bundle.train),
        "val_images": len(bundle.val),
        "test_images": len(bundle.test),
        "micro_batch_size": micro_batch,
        "accumulation_steps": accumulation,
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "best_epoch": fit_result.best_epoch,
        "stopped_early": fit_result.stopped_early,
    }
    summary: dict[str, Any] = {
        **extra,
        "metrics": metrics,
        "history": fit_result.history,
        "run_dir": str(run_dir),
        "seconds": seconds,
        "peak_memory_gb": peak,
        "device": str(chosen),
        "test_accuracy": metrics["test_accuracy"],
        "best_val_accuracy": metrics["best_val_accuracy"],
    }
    if write_summary:
        summary_path = write_run_summary(
            run_dir,
            device=str(chosen),
            gpu_name=hardware.get("gpu_name"),
            peak_memory_gb=peak,
            batch_size=config.train.batch_size,
            image_size=config.data.image_size,
            epochs=len(fit_result.history),
            seconds=seconds,
            metrics=metrics,
            config=config.to_dict(),
            extra=extra,
        )
        summary["summary_path"] = str(summary_path)
        logger.info("Wrote run summary to %s", summary_path)
        if write_plots:
            curves = viz.plot_learning_curves(
                fit_result.history, run_dir / "learning_curves.png", title=config.run_name
            )
            matrix = viz.plot_confusion_matrix(
                predictions, targets, bundle.class_names, run_dir / "confusion_matrix.png"
            )
            summary["figures"] = [str(curves), str(matrix)]

    logger.info(
        "Finished in %.1fs | test acc %.3f | peak mem %s GB",
        seconds,
        metrics["test_accuracy"],
        peak,
    )
    return summary


def load_and_train(
    config_path: str | Path,
    *,
    smoke: bool = False,
    device: str | None = None,
    simulate_8gb: bool = False,
    epochs: int | None = None,
    batch_size: int | None = None,
    image_size: int | None = None,
    run_name: str | None = None,
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Load a YAML config, apply overrides, and execute run_training."""
    config = load_config(config_path)
    if smoke:
        config = smoke_override(config)
    config = with_overrides(
        config,
        epochs=epochs,
        batch_size=batch_size,
        image_size=image_size,
        run_name=run_name,
        output_dir=output_dir,
    )
    return run_training(config, device=device, simulate_8gb=simulate_8gb)
