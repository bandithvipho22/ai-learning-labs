"""Hyperparameter search, seed variance and learning-curve diagnosis.

Tuning is only allowed on the validation split. The test split stays untouched
until final evaluation, which is the discipline the handbook teaches in Lesson
6.7.
"""

from __future__ import annotations

import csv
import dataclasses
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cnnlab import train as train_module
from cnnlab.config import DataConfig, ModelConfig, RunConfig, TrainConfig, smoke_override

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trial:
    """One sampled hyperparameter combination.

    Attributes:
        index: One-based trial number.
        lr: Learning rate.
        batch_size: Effective batch size.
        dropout: Classifier dropout.
        weight_decay: Weight decay.
    """

    index: int
    lr: float
    batch_size: int
    dropout: float
    weight_decay: float


@dataclass(frozen=True)
class Diagnosis:
    """Result of reading a pair of learning curves.

    Attributes:
        label: ``underfitting``, ``overfitting`` or ``healthy``.
        advice: Short, actionable next step.
        evidence: Human-readable numbers behind the decision.
    """

    label: str
    advice: str
    evidence: str


def sample_trial(index: int, rng: random.Random, smoke: bool = False) -> Trial:
    """Sample one random-search trial.

    Learning rate and weight decay are sampled on a log scale because they span
    orders of magnitude. Batch size and dropout come from small sensible sets.

    Args:
        index: One-based trial number.
        rng: Seeded Python random generator.
        smoke: Use tiny values that fit a synthetic CPU run.

    Returns:
        A :class:`Trial`.
    """
    if smoke:
        lr = 10 ** rng.uniform(-4, -2)
        batch_choices = (4, 8)
        weight_decay = 10 ** rng.uniform(-6, -3)
        dropout_choices = (0.0, 0.1, 0.2)
    else:
        lr = 10 ** rng.uniform(-4, -2)
        batch_choices = (16, 32)
        weight_decay = 10 ** rng.uniform(-6, -2)
        dropout_choices = (0.0, 0.2, 0.3, 0.5)
    return Trial(
        index=index,
        lr=round(lr, 7),
        batch_size=rng.choice(batch_choices),
        dropout=rng.choice(dropout_choices),
        weight_decay=round(weight_decay, 8),
    )


def trial_config(base: RunConfig, trial: Trial) -> RunConfig:
    """Apply one :class:`Trial` to a base configuration.

    Args:
        base: Base experiment.
        trial: Sampled values.

    Returns:
        A new :class:`RunConfig`.
    """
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
    """Run a seeded random search and write ``experiments.csv``.

    Args:
        base: Base configuration. Only hyperparameters are changed.
        trials: Number of trials to run.
        epochs: Optional shorter epoch count for each trial.
        smoke: Shrink the base configuration to synthetic CPU settings.
        device: Optional device override.
        output_dir: Folder for trial runs and ``experiments.csv``.
        seed: Sampling seed.

    Returns:
        One row per trial with the sampled values and validation metrics.

    Raises:
        ValueError: If ``trials`` is not positive.
    """
    if trials < 1:
        raise ValueError("trials must be positive")
    rng = random.Random(seed)
    if smoke:
        base = smoke_override(base)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index in range(1, trials + 1):
        trial = sample_trial(index, rng, smoke=smoke)
        config = trial_config(base, trial)
        if config.data.source == "synthetic":
            config = RunConfig(
                run_name=config.run_name,
                description=config.description,
                data=dataclasses.replace(config.data, root=str(root / f"trial_{index:02d}_data")),
                model=config.model,
                train=config.train,
            )
        if epochs is not None:
            config = RunConfig(
                run_name=config.run_name,
                description=config.description,
                data=config.data,
                model=config.model,
                train=dataclasses.replace(config.train, epochs=epochs),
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
                config,
                device=device,
                write_plots=False,
                write_summary=False,
            )
            row["val_loss"] = round(float(result["metrics"]["best_val_loss"]), 6)
            row["val_accuracy"] = round(float(result["metrics"]["best_val_accuracy"]), 6)
            row["test_accuracy"] = round(float(result["metrics"]["test_accuracy"]), 6)
            row["seconds"] = result["seconds"]
        except Exception as exc:  # one bad trial must not destroy the log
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
    """Train the same configuration with several seeds.

    Args:
        base: Base configuration.
        seeds: Seeds to run. The handbook asks for three.
        smoke: Shrink to synthetic CPU settings.
        device: Optional device override.
        output_dir: Folder for the runs and ``seed_variance.csv``.

    Returns:
        Dictionary with ``mean_accuracy``, ``std_accuracy`` and per-seed rows.
    """
    if len(seeds) < 2:
        raise ValueError("use at least two seeds to estimate variance")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        config = smoke_override(base) if smoke else base
        config = RunConfig(
            run_name=f"seed_{seed}",
            description=config.description,
            data=dataclasses.replace(
                config.data,
                seed=seed,
                root=(
                    str(root / f"seed_{seed}_data")
                    if config.data.source == "synthetic"
                    else config.data.root
                ),
            ),
            model=config.model,
            train=dataclasses.replace(
                config.train,
                seed=seed,
                output_dir=str(root),
                run_name=f"seed_{seed}",
            ),
        )
        result = train_module.run_training(
            config,
            device=device,
            write_plots=False,
            write_summary=True,
        )
        rows.append(
            {
                "seed": seed,
                "val_accuracy": round(float(result["metrics"]["best_val_accuracy"]), 6),
                "test_accuracy": round(float(result["metrics"]["test_accuracy"]), 6),
                "seconds": result["seconds"],
            }
        )
    import statistics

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
    logger.info(
        "Validation accuracy %.3f +/- %.3f over %d seeds",
        summary["mean_accuracy"],
        summary["std_accuracy"],
        len(seeds),
    )
    return summary


def diagnose_learning_curve(train_losses: list[float], val_losses: list[float]) -> Diagnosis:
    """Classify a learning curve as underfitting, overfitting or healthy.

    The rule uses the end of the curve, the gap between training and validation,
    and whether validation loss is still rising.

    Args:
        train_losses: Training loss per epoch.
        val_losses: Validation loss per epoch.

    Returns:
        A :class:`Diagnosis` with a label and advice.

    Raises:
        ValueError: If the lists differ in length or are empty.
    """
    if len(train_losses) != len(val_losses):
        raise ValueError("train and validation curves must have the same length")
    if len(train_losses) < 2:
        raise ValueError("need at least two epochs to diagnose a curve")

    first_train, last_train = float(train_losses[0]), float(train_losses[-1])
    last_val = float(val_losses[-1])
    best_val = min(float(value) for value in val_losses)
    gap = last_val - last_train
    improvement = (first_train - last_train) / max(abs(first_train), 1e-9)
    window = max(1, len(val_losses) // 3)
    recent_low = min(float(value) for value in val_losses[-window:])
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
    """Diagnose rows loaded from ``history.csv``.

    Args:
        history: Rows with ``train_loss`` and ``val_loss``.

    Returns:
        A :class:`Diagnosis`.
    """
    return diagnose_learning_curve(
        [float(row["train_loss"]) for row in history],
        [float(row["val_loss"]) for row in history],
    )


def load_history(path: str | Path) -> list[dict[str, float]]:
    """Read ``history.csv`` into a list of float dictionaries.

    Args:
        path: CSV path, or a run folder containing ``history.csv``.

    Returns:
        One dictionary per epoch.

    Raises:
        FileNotFoundError: If the file is missing.
    """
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
    """Return a short description of the random-search space.

    Args:
        smoke: Describe the smaller smoke-mode choices.
    """
    if smoke:
        return (
            "smoke space: lr 1e-4..1e-2 (log); batch 4 or 8; dropout 0.0/0.1/0.2; "
            "weight decay 1e-6..1e-3 (log)"
        )
    return (
        "lr: log-uniform 1e-4..1e-2; batch: 16 or 32; dropout: 0.0/0.2/0.3/0.5; "
        "weight decay: log-uniform 1e-6..1e-2"
    )


def make_trial_config(
    base: RunConfig,
    index: int,
    rng: random.Random,
    *,
    smoke: bool = False,
) -> RunConfig:
    """Convenience wrapper combining :func:`sample_trial` and :func:`trial_config`."""
    return trial_config(base, sample_trial(index, rng, smoke=smoke))


def replace_data(config: RunConfig, data: DataConfig) -> RunConfig:
    """Return a copy with a new data configuration."""
    return RunConfig(config.run_name, config.description, data, config.model, config.train)


def replace_model(config: RunConfig, model: ModelConfig) -> RunConfig:
    """Return a copy with a new model configuration."""
    return RunConfig(config.run_name, config.description, config.data, model, config.train)


def replace_train(config: RunConfig, train: TrainConfig) -> RunConfig:
    """Return a copy with new training settings."""
    return RunConfig(config.run_name, config.description, config.data, config.model, train)
