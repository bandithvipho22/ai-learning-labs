"""A small random search over learning rate, dropout, batch size and image size.

Each trial is a complete, seeded training run. Results are appended to
``reports/experiment_log.csv`` and the best checkpoint is **not** overwritten:
tuning is for choosing settings, the final ``src.train`` run produces the model.

Examples::

    python -m src.tune --smoke --trials 4
    python -m src.tune --config configs/smallcnn.yaml --trials 6
"""

from __future__ import annotations

import argparse
import logging
import random
from typing import Any

import labkit

from src.train import run_training
from src.utils import (
    Timer,
    apply_smoke_overrides,
    deep_merge,
    format_seconds,
    load_config,
    project_path,
    read_experiment_log,
    seed_everything,
)

LOGGER = logging.getLogger(__name__)

SMOKE_SPACE = {
    "image_size": [48, 64],
    "lr": [0.0005, 0.001, 0.003],
    "dropout": [0.1, 0.3],
    "batch_size": [8, 16],
    "weight_decay": [0.0, 0.0001],
}
FULL_SPACE = {
    "image_size": [160, 224],
    "lr": [0.0001, 0.0003, 0.001],
    "dropout": [0.2, 0.4],
    "batch_size": [16, 32],
    "weight_decay": [0.0, 0.0001, 0.001],
}


def sample_config(
    base: dict[str, Any],
    rng: random.Random,
    trial: int,
    space: dict[str, list[Any]],
    epochs: int | None = None,
) -> dict[str, Any]:
    """Draw one trial configuration and give it a unique run name.

    Args:
        base: Base configuration.
        rng: Seeded random generator.
        trial: Trial number, used in the run name.
        space: Search space mapping a key to possible values.
        epochs: Optional epoch override for every trial.

    Returns:
        A new configuration dictionary.
    """
    name = f"tune_{trial:02d}"
    overrides: dict[str, Any] = {
        "data": {"image_size": rng.choice(space["image_size"])},
        "model": {"dropout": rng.choice(space["dropout"])},
        "train": {
            "lr": rng.choice(space["lr"]),
            "batch_size": rng.choice(space["batch_size"]),
            "weight_decay": rng.choice(space["weight_decay"]),
            "output_dir": f"outputs/tune/{name}",
        },
        "run_name": name,
    }
    if epochs is not None:
        overrides["train"]["epochs"] = epochs
    return deep_merge(base, overrides)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    """Run the random search and return the experiment rows in score order."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Random search for a good training configuration.")
    parser.add_argument(
        "--config", default="configs/smallcnn.yaml", help="Base YAML configuration."
    )
    parser.add_argument("--smoke", action="store_true", help="Tiny synthetic CPU search.")
    parser.add_argument("--trials", type=int, default=None, help="Number of trials (default 4).")
    parser.add_argument("--epochs", type=int, default=None, help="Epochs per trial.")
    parser.add_argument("--device", default=None, help="Override device: cpu, cuda or mps.")
    parser.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="Cap CUDA memory as if the GPU had 8 GB.",
    )
    args = parser.parse_args(argv)
    if args.simulate_8gb:
        labkit.simulate_memory_limit(8.0)

    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    rng = random.Random(seed)
    space = SMOKE_SPACE if args.smoke else FULL_SPACE
    trials = args.trials if args.trials is not None else 4
    epochs = args.epochs
    if epochs is None and args.smoke:
        epochs = 2
    device = labkit.get_device(args.device)

    LOGGER.info("Starting %d tuning trials (%s mode)", trials, "smoke" if args.smoke else "full")
    clock = Timer()
    with clock:
        for trial in range(1, trials + 1):
            trial_config = sample_config(config, rng, trial, space, epochs=epochs)
            LOGGER.info("Trial %d/%d: %s", trial, trials, trial_config["run_name"])
            result = run_training(
                trial_config,
                device=device,
                save_model=False,
                notes="random-search tuning trial",
            )
            LOGGER.info(
                "Trial %d validation accuracy %.3f in %s",
                trial,
                result["metrics"]["best_val_accuracy"],
                format_seconds(result["seconds"]),
            )

    rows = read_experiment_log(project_path("reports", "experiment_log.csv"))
    tuning_rows = [row for row in rows if row.get("run", "").startswith("tune_")]
    tuning_rows.sort(key=lambda row: float(row.get("val_accuracy") or 0.0), reverse=True)

    print("")
    print("Tuning results (best validation accuracy first)")
    print("run        model      image  batch  epochs  lr       val_acc")
    for row in tuning_rows:
        print(
            f"{row.get('run', ''):10s} {row.get('model', ''):10s} "
            f"{row.get('image_size', ''):>5s} {row.get('batch_size', ''):>6s} "
            f"{row.get('epochs', ''):>7s} {row.get('lr', ''):>8s} "
            f"{float(row.get('val_accuracy') or 0.0):.3f}"
        )
    print("")
    print(f"Total tuning time: {format_seconds(clock.elapsed())}")
    print("Best settings are a suggestion; retrain with src.train before evaluating.")
    return tuning_rows


if __name__ == "__main__":
    main()
