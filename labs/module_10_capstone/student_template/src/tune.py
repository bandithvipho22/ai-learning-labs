"""STUDENT TEMPLATE — a small random search over training settings.

Your job:
1. Define a search space: learning rate, batch size, dropout and image size are
   enough. Four to eight trials.
2. Train each trial with the same fixed seed policy and the validation split.
3. Append every trial to ``reports/experiment_log.csv``.
4. Never overwrite the final model checkpoint from a tuning trial.

Hints:
- Reuse ``src.train.run_training`` with ``save_model=False``.
- Record validation accuracy and validation loss. Accuracy alone hides
  differences; use loss to break ties.
- Report the best settings, then retrain the final model with ``src.train``.

The reference solution is in ``../reference_project/src/tune.py``.
"""

from __future__ import annotations

import argparse
import logging
import random
from typing import Any

import labkit
from src.train import run_training
from src.utils import apply_smoke_overrides, deep_merge, load_config, seed_everything

LOGGER = logging.getLogger(__name__)

SEARCH_SPACE = {
    "image_size": [160, 224],
    "lr": [0.0001, 0.0003, 0.001],
    "dropout": [0.2, 0.4],
    "batch_size": [16, 32],
}


def sample_config(
    base: dict[str, Any],
    rng: random.Random,
    trial: int,
    space: dict[str, list[Any]],
    epochs: int | None = None,
) -> dict[str, Any]:
    """Draw one trial configuration and give it a unique run name.

    TODO: use ``rng.choice`` for each key and merge the values into ``base``.
    """
    raise NotImplementedError("TODO: implement sample_config in src/tune.py")


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    """Run the random search and return the experiment rows in score order."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Random search for your project.")
    parser.add_argument("--config", default="configs/smoke.yaml", help="Base YAML configuration.")
    parser.add_argument("--smoke", action="store_true", help="Tiny synthetic CPU search.")
    parser.add_argument("--trials", type=int, default=4, help="Number of trials.")
    parser.add_argument("--epochs", type=int, default=None, help="Epochs per trial.")
    parser.add_argument("--device", default=None, help="Override device: cpu, cuda or mps.")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    seed_everything(int(config.get("seed", 42)))
    rng = random.Random(int(config.get("seed", 42)))
    device = labkit.get_device(args.device)

    # TODO: loop over trials, call sample_config + run_training, then print a
    # sorted table. Remove these two lines when you are done.
    del rng, device, deep_merge, run_training
    raise NotImplementedError("TODO: implement the tuning loop in src/tune.py")


if __name__ == "__main__":
    main()
