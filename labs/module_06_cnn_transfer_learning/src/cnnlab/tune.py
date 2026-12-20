"""Hyperparameter search, seed variance, and learning curve diagnostics."""

from __future__ import annotations

import csv
import dataclasses
import logging
import random
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cnnlab import train as train_module
from cnnlab.config import RunConfig, smoke_override

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trial:
    """Sampled hyperparameter configuration for one random search trial."""

    index: int
    lr: float
    batch_size: int
    dropout: float
    weight_decay: float


@dataclass(frozen=True)
class Diagnosis:
    """Learning curve diagnosis label, recommendation, and summary metrics."""

    label: str
    advice: str
    evidence: str


def sample_trial(index: int, rng: random.Random, smoke: bool = False) -> Trial:
    """Sample one hyperparameter combination using log uniform rate scales."""
    if smoke:
        batch_choices, dropout_choices, wd_max = (4, 8), (0.0, 0.1, 0.2), -3
    else:
        batch_choices, dropout_choices, wd_max = (16, 32), (0.0, 0.2, 0.3, 0.5), -2
    return Trial(
        index=index,
        lr=round(10 ** rng.uniform(-4, -2), 7),
        batch_size=rng.choice(batch_choices),
        dropout=rng.choice(dropout_choices),
        weight_decay=round(10 ** rng.uniform(-6, wd_max), 8),
    )


def trial_config(base: RunConfig, trial: Trial) -> RunConfig:
    """Return a copy of base configured with the given trial hyperparameters."""
    train = dataclasses.replace(
        base.train,
        lr=trial.lr,
        batch_size=trial.batch_size,
        weight_decay=trial.weight_decay,
        run_name=f"trial_{trial.index:02d}",
    )
    model = dataclasses.replace(base.model, dropout=trial.dropout)
    return RunConfig(
        run_name=train.run_name,
        description=base.description,
        data=base.data,
        model=model,
        train=train,
    )


def random_search(
    base: RunConfig,
    *,
    trials: int = 8,
    epochs: int | None = None,
    smoke: bool = False,
    device: str | None = None,
    output_dir: str | Path = "outputs/tuning",
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run seeded random hyperparameter trials and write experiments.csv."""
    if trials < 1:
        raise ValueError("trials must be positive")
    rng = random.Random(seed)
    if smoke:
        base = smoke_override(base)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cnnlab_tuning_") as tmp_data:
        for index in range(1, trials + 1):
            trial = sample_trial(index, rng, smoke=smoke)
            config = trial_config(base, trial)
            data = (
                dataclasses.replace(
                    config.data, root=str(Path(tmp_data) / f"trial_{index:02d}_data")
                )
                if config.data.source == "synthetic"
                else config.data
            )
            train = (
                dataclasses.replace(config.train, epochs=epochs)
                if epochs is not None
                else config.train
            )
            config = RunConfig(
                run_name=config.run_name,
                description=config.description,
                data=data,
                model=config.model,
                train=train,
            )
            logger.info(
                "trial %d/%d | lr %.2e | batch %d | dropout %.2f | wd %.1e",
                index,
                trials,
                trial.lr,
                trial.batch_size,
                trial.dropout,
                trial.weight_decay,
            )
            row: dict[str, Any] = {
                "trial": index,
                "lr": trial.lr,
                "batch_size": trial.batch_size,
                "dropout": trial.dropout,
                "weight_decay": trial.weight_decay,
                "val_loss": "",
                "val_accuracy": "",
                "test_accuracy": "",
                "seconds": "",
                "error": "",
            }
            try:
                result = train_module.run_training(
                    config, device=device, write_plots=False, write_summary=False
                )
                row["val_loss"] = round(float(result["metrics"]["best_val_loss"]), 6)
                row["val_accuracy"] = round(float(result["metrics"]["best_val_accuracy"]), 6)
                row["test_accuracy"] = round(float(result["metrics"]["test_accuracy"]), 6)
                row["seconds"] = result["seconds"]
            except Exception as exc:
                logger.exception("trial %d failed", index)
                row["error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)

    csv_path = root / "experiments.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d trials to %s", len(rows), csv_path)
    return rows


def seed_variance(
    base: RunConfig,
    *,
    seeds: tuple[int, ...] = (1, 2, 3),
    smoke: bool = False,
    device: str | None = None,
    output_dir: str | Path = "outputs/seed_variance",
) -> dict[str, Any]:
    """Train identical settings across multiple seeds and compute accuracy spread."""
    if len(seeds) < 2:
        raise ValueError("use at least two seeds to estimate variance")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="cnnlab_seeds_") as tmp_data:
        for seed in seeds:
            cfg = smoke_override(base) if smoke else base
            data_root = (
                str(Path(tmp_data) / f"seed_{seed}_data")
                if cfg.data.source == "synthetic"
                else cfg.data.root
            )
            config = RunConfig(
                run_name=f"seed_{seed}",
                description=cfg.description,
                data=dataclasses.replace(cfg.data, seed=seed, root=data_root),
                model=cfg.model,
                train=dataclasses.replace(
                    cfg.train, seed=seed, output_dir=str(root), run_name=f"seed_{seed}"
                ),
            )
            result = train_module.run_training(
                config, device=device, write_plots=False, write_summary=True
            )
            rows.append(
                {
                    "seed": seed,
                    "val_accuracy": round(float(result["metrics"]["best_val_accuracy"]), 6),
                    "test_accuracy": round(float(result["metrics"]["test_accuracy"]), 6),
                    "seconds": result["seconds"],
                }
            )

    accuracies = [float(row["val_accuracy"]) for row in rows]
    summary = {
        "mean_accuracy": round(statistics.fmean(accuracies), 6),
        "std_accuracy": round(statistics.stdev(accuracies), 6),
        "seeds": list(seeds),
        "rows": rows,
    }
    csv_path = root / "seed_variance.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return summary


def diagnose_learning_curve(train_losses: list[float], val_losses: list[float]) -> Diagnosis:
    """Classify loss curves as underfitting, overfitting, or healthy."""
    if len(train_losses) != len(val_losses):
        raise ValueError("train and validation curves must have the same length")
    if len(train_losses) < 2:
        raise ValueError("need at least two epochs to diagnose a curve")

    first_train, last_train = float(train_losses[0]), float(train_losses[-1])
    last_val = float(val_losses[-1])
    best_val = min(float(v) for v in val_losses)
    gap = last_val - last_train
    improvement = (first_train - last_train) / max(abs(first_train), 1e-9)
    window = max(1, len(val_losses) // 3)
    recent_low = min(float(v) for v in val_losses[-window:])
    val_rising = last_val > recent_low * 1.05 or last_val > best_val * 1.1
    evidence = (
        f"train {first_train:.3f}->{last_train:.3f} ({improvement:+.0%}), "
        f"val final {last_val:.3f}, gap {gap:+.3f}, best val {best_val:.3f}"
    )

    if last_train > 0.8 and improvement < 0.30:
        return Diagnosis(
            "underfitting",
            "Train longer, raise the learning rate, or use a larger model/features.",
            evidence,
        )
    if gap > 0.25 and (val_rising or last_train < 0.35):
        return Diagnosis(
            "overfitting",
            "Add augmentation, dropout or weight decay; stop early and keep the best epoch.",
            evidence,
        )
    if last_train > 0.6 and last_val > 0.7:
        return Diagnosis(
            "underfitting",
            "The network is not learning enough: check labels, raise lr, train longer.",
            evidence,
        )
    return Diagnosis(
        "healthy",
        "Train and validation are close. Evaluate once on the test set and stop tuning.",
        evidence,
    )


def diagnose_history(history: list[dict[str, float]]) -> Diagnosis:
    """Diagnose epoch rows loaded from history.csv."""
    return diagnose_learning_curve(
        [float(row["train_loss"]) for row in history],
        [float(row["val_loss"]) for row in history],
    )


def load_history(path: str | Path) -> list[dict[str, float]]:
    """Read history.csv from a file path or run directory."""
    source = Path(path)
    if source.is_dir():
        source = source / "history.csv"
    if not source.exists():
        raise FileNotFoundError(f"history not found: {source}")
    with source.open("r", encoding="utf-8") as handle:
        return [
            {
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "train_accuracy": float(row["train_accuracy"]),
                "val_loss": float(row["val_loss"]),
                "val_accuracy": float(row["val_accuracy"]),
            }
            for row in csv.DictReader(handle)
        ]


def describe_trial_space(smoke: bool = False) -> str:
    """Return a concise summary of the random search hyperparameter ranges."""
    if smoke:
        return "smoke space: lr 1e-4..1e-2 (log); batch 4 or 8; dropout 0.0/0.1/0.2; wd 1e-6..1e-3"
    return "lr: log 1e-4..1e-2; batch: 16 or 32; dropout: 0.0/0.2/0.3/0.5; wd: log 1e-6..1e-2"
