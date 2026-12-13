"""STUDENT TEMPLATE — train your model.

Your job:
1. Implement ``train_one_epoch`` and ``evaluate_loader``.
2. Implement ``run_training``: seed, data, model, loss, optimiser, loop, best
   validation checkpoint, run summary and metadata.
3. Support ``--smoke``: 1–3 epochs on the synthetic fixture, no downloads, under
   three minutes on a CPU.
4. On CUDA, use ``torch.amp.autocast`` plus ``GradScaler`` and ``labkit.auto_batch_size``
   for out-of-memory back-off. On CPU everything must still work.

Hints:
- Always call ``optimizer.zero_grad(set_to_none=True)`` before backward.
- Save the best checkpoint by validation accuracy; break ties with validation
  loss. Never choose a checkpoint using the test split.
- Write ``outputs/<run>/run_summary.json`` with ``labkit.write_run_summary``.
- Write ``models/model_meta.json`` with classes, image size, normalisation, seed,
  dataset and checkpoint hash.

The reference solution is in ``../reference_project/src/train.py``.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import torch
from torch import nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader

from src.utils import apply_smoke_overrides, deep_merge, load_config

LOGGER = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    accumulation_steps: int = 1,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Train for one epoch and return mean loss, accuracy and sample count.

    TODO: implement the forward pass, loss, backward pass, scaler step and the
    running counters. Use autocast only when ``device.type == "cuda"``.
    """
    raise NotImplementedError("TODO: implement train_one_epoch in src/train.py")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate without changing weights; return loss, accuracy and samples.

    TODO: call ``model.eval()``, use ``torch.no_grad()``, and never call
    ``optimizer.step()`` here.
    """
    raise NotImplementedError("TODO: implement evaluate_loader in src/train.py")


def run_training(
    config: dict[str, Any],
    device: torch.device | None = None,
    save_model: bool = True,
    notes: str = "training run",
) -> dict[str, Any]:
    """Run a complete training job from a resolved configuration.

    Return a dictionary with ``run_dir``, ``metrics``, ``seconds`` and
    ``batch_size`` so the command-line summary can print it.

    TODO: implement the full loop described in the file header.
    """
    raise NotImplementedError("TODO: implement run_training in src/train.py")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for ``python -m src.train``."""
    parser = argparse.ArgumentParser(description="Train your image classifier.")
    parser.add_argument("--config", default="configs/smoke.yaml", help="YAML configuration file.")
    parser.add_argument("--smoke", action="store_true", help="Tiny synthetic CPU run.")
    parser.add_argument("--device", default=None, help="Override device: cpu, cuda or mps.")
    parser.add_argument("--simulate-8gb", action="store_true", help="Cap CUDA memory at 8 GB.")
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load pretrained weights.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override the batch size.")
    parser.add_argument("--image-size", type=int, default=None, help="Override the input size.")
    parser.add_argument("--model", default=None, help="Override the model name.")
    parser.add_argument("--output-dir", default=None, help="Override the run output folder.")
    parser.add_argument("--run-name", default=None, help="Name used in the experiment log.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Train from the command line and print a short summary.

    TODO: load the config, apply ``--smoke``, apply the CLI overrides with
    ``deep_merge``, choose the device with ``labkit.get_device`` and call
    ``run_training``. Keep this entry point so ``make train`` works.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides.setdefault("train", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides.setdefault("train", {})["batch_size"] = args.batch_size
    if args.image_size is not None:
        overrides.setdefault("data", {})["image_size"] = args.image_size
    if args.model is not None:
        overrides.setdefault("model", {})["name"] = args.model
    if args.no_pretrained:
        overrides.setdefault("model", {})["pretrained"] = False
    if args.output_dir is not None:
        overrides.setdefault("train", {})["output_dir"] = args.output_dir
    if args.run_name is not None:
        overrides["run_name"] = args.run_name
    if overrides:
        config = deep_merge(config, overrides)
    result = run_training(config)
    print(f"Run folder : {result['run_dir']}")
    print(f"Best val   : {result['metrics']['best_val_accuracy']:.3f}")
    print(f"Seconds    : {result['seconds']:.1f}")
    return result


if __name__ == "__main__":
    main()
