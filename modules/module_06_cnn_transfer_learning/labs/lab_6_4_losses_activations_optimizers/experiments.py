"""Lab 6.4: activations, losses, optimisers and the learning-rate sweep.

The experiment trains a small MLP with four activation functions, compares
plain cross-entropy with label smoothing, compares SGD, SGD+momentum, Adam and
AdamW, and sweeps the learning rate from 1e-5 to 1e-1. One dashboard figure and
``results.csv`` collect everything.

Run the fast synthetic version::

    python labs/lab_6_4_losses_activations_optimizers/experiments.py --smoke

The default run uses a CIFAR-10 subset and downloads it once.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from labkit.plotting import PALETTE, save_figure, set_style

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import engine, viz  # noqa: E402
from cnnlab.config import DataConfig  # noqa: E402
from cnnlab.data import build_datasets, imagefolder_bundle, make_loaders  # noqa: E402
from labkit import make_synthetic_imagefolder, set_seed  # noqa: E402

ACTIVATIONS = ("relu", "leaky_relu", "tanh", "sigmoid")
LEARNING_RATES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)


class ActivationMLP(nn.Module):
    """Three-hidden-layer MLP with a switchable activation.

    Args:
        image_size: Square input side length.
        num_classes: Number of output logits.
        activation: ``relu``, ``leaky_relu``, ``tanh`` or ``sigmoid``.
        hidden: Width of the first two hidden layers.
    """

    def __init__(
        self,
        image_size: int,
        num_classes: int,
        activation: str = "relu",
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.activation_name = activation
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, hidden),
            self._activation(activation),
            nn.Linear(hidden, hidden // 2),
            self._activation(activation),
            nn.Linear(hidden // 2, hidden // 4),
            self._activation(activation),
            nn.Linear(hidden // 4, num_classes),
        )

    @staticmethod
    def _activation(name: str) -> nn.Module:
        if name == "relu":
            return nn.ReLU()
        if name == "leaky_relu":
            return nn.LeakyReLU(0.1)
        if name == "tanh":
            return nn.Tanh()
        if name == "sigmoid":
            return nn.Sigmoid()
        raise ValueError(f"unknown activation {name!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits."""
        return self.net(x)


def prepare_loaders(smoke: bool) -> tuple[dict[str, Any], list[str], int]:
    """Create the datasets used by every sub-experiment."""
    if smoke:
        root = MODULE_ROOT / "outputs" / "lab_6_4" / "synthetic_data"
        make_synthetic_imagefolder(root, classes=["cat", "dog", "bird"], per_class=18, size=48)
        bundle = imagefolder_bundle(root, image_size=32)
    else:
        config = DataConfig(
            source="cifar10",
            root=str(MODULE_ROOT / "data" / "cifar10"),
            image_size=32,
            per_class=200,
            val_fraction=0.15,
            test_fraction=0.15,
            download=True,
            augment=True,
            num_workers=None,
            seed=42,
        )
        bundle = build_datasets(config, model_name="small_cnn", pretrained=False)
    loaders = make_loaders(bundle, batch_size=32, num_workers=0, seed=42)
    return loaders, bundle.class_names, bundle.num_classes


def quick_train(
    model: nn.Module,
    loaders: dict[str, Any],
    epochs: int,
    max_steps: int | None,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> tuple[list[dict[str, float]], torch.nn.Module]:
    """Train a fresh model and return its history."""
    result = engine.fit(
        model,
        loaders,
        criterion,
        optimizer,
        torch.device("cpu"),
        epochs=epochs,
        use_amp=False,
        max_steps=max_steps,
        early_stopping_patience=0,
        grad_clip=None,
    )
    return result.history, model


def layer_gradient_norms(
    model: nn.Module, loader: Any, criterion: nn.Module
) -> tuple[list[str], list[float]]:
    """Compute mean absolute gradient for every weight matrix."""
    model.train()
    images, labels = next(iter(loader))
    model.zero_grad(set_to_none=True)
    loss = criterion(model(images), labels)
    loss.backward()
    names: list[str] = []
    norms: list[float] = []
    for name, parameter in model.named_parameters():
        if name.endswith("weight"):
            names.append(name.replace(".weight", ""))
            norms.append(float(parameter.grad.abs().mean().item()))
    model.zero_grad(set_to_none=True)
    return names, norms


def add_curve_rows(
    rows: list[dict[str, Any]], section: str, name: str, history: list[dict[str, float]]
) -> None:
    for row in history:
        rows.append(
            {
                "section": section,
                "name": name,
                "metric": f"train_loss_epoch_{row['epoch']}",
                "value": row["train_loss"],
            }
        )
        rows.append(
            {
                "section": section,
                "name": name,
                "metric": f"val_loss_epoch_{row['epoch']}",
                "value": row["val_loss"],
            }
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Losses, activations and optimisers lab")
    parser.add_argument("--smoke", action="store_true", help="synthetic data, one step per model")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_4"),
        help="figure and CSV folder",
    )
    args = parser.parse_args(argv)
    set_seed(42)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    loaders, class_names, num_classes = prepare_loaders(args.smoke)
    epochs = 1 if args.smoke else 3
    max_steps = 1 if args.smoke else None
    hidden = 64 if args.smoke else 256
    print(f"Data: {len(loaders['train'].dataset)} train images, {len(class_names)} classes")

    rows: list[dict[str, Any]] = []
    activation_histories: dict[str, list[dict[str, float]]] = {}
    activation_norms: dict[str, list[float]] = {}
    activation_epochs = 1 if args.smoke else 3

    print("\n== Activations ==")
    gradient_names: list[str] = []
    criterion = nn.CrossEntropyLoss()
    for activation in ACTIVATIONS:
        model = ActivationMLP(32, num_classes, activation=activation, hidden=hidden)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        history, trained = quick_train(
            model, loaders, activation_epochs, max_steps, optimizer, criterion
        )
        activation_histories[activation] = history
        gradient_names, norms = layer_gradient_norms(trained, loaders["train"], criterion)
        activation_norms[activation] = norms
        final = history[-1]
        rows.extend(
            [
                {
                    "section": "activation",
                    "name": activation,
                    "metric": "final_val_loss",
                    "value": final["val_loss"],
                },
                {
                    "section": "activation",
                    "name": activation,
                    "metric": "final_val_accuracy",
                    "value": final["val_accuracy"],
                },
                {
                    "section": "activation",
                    "name": activation,
                    "metric": "mean_gradient_norm",
                    "value": sum(norms) / len(norms),
                },
            ]
        )
        add_curve_rows(rows, "activation", activation, history)
        print(
            f"  {activation:<11} val loss {final['val_loss']:.4f} "
            f"acc {final['val_accuracy']:.3f} | mean |grad| {sum(norms) / len(norms):.2e}"
        )

    print("\n== Cross-entropy versus label smoothing ==")
    loss_histories: dict[str, list[dict[str, float]]] = {}
    for label, smoothing in (("cross_entropy", 0.0), ("label_smoothing_0.1", 0.1)):
        model = ActivationMLP(32, num_classes, activation="relu", hidden=hidden)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        history, _ = quick_train(
            model,
            loaders,
            epochs,
            max_steps,
            optimizer,
            nn.CrossEntropyLoss(label_smoothing=smoothing),
        )
        loss_histories[label] = history
        final = history[-1]
        rows.extend(
            [
                {
                    "section": "loss",
                    "name": label,
                    "metric": "final_val_loss",
                    "value": final["val_loss"],
                },
                {
                    "section": "loss",
                    "name": label,
                    "metric": "final_val_accuracy",
                    "value": final["val_accuracy"],
                },
            ]
        )
        print(f"  {label:<20} val loss {final['val_loss']:.4f} acc {final['val_accuracy']:.3f}")

    print("\n== Optimisers ==")
    optimizer_histories: dict[str, list[dict[str, float]]] = {}
    optimizer_specs = {
        "sgd": lambda params: torch.optim.SGD(params, lr=0.01),
        "sgd_momentum": lambda params: torch.optim.SGD(params, lr=0.01, momentum=0.9),
        "adam": lambda params: torch.optim.Adam(params, lr=1e-3),
        "adamw": lambda params: torch.optim.AdamW(params, lr=1e-3, weight_decay=0.01),
    }
    for name, factory in optimizer_specs.items():
        model = ActivationMLP(32, num_classes, activation="relu", hidden=hidden)
        history, _ = quick_train(
            model,
            loaders,
            epochs,
            max_steps,
            factory(model.parameters()),
            nn.CrossEntropyLoss(),
        )
        optimizer_histories[name] = history
        final = history[-1]
        rows.extend(
            [
                {
                    "section": "optimizer",
                    "name": name,
                    "metric": "final_val_loss",
                    "value": final["val_loss"],
                },
                {
                    "section": "optimizer",
                    "name": name,
                    "metric": "final_val_accuracy",
                    "value": final["val_accuracy"],
                },
            ]
        )
        add_curve_rows(rows, "optimizer", name, history)
        print(f"  {name:<14} val loss {final['val_loss']:.4f} acc {final['val_accuracy']:.3f}")

    print("\n== Learning-rate sweep ==")
    sweep_losses: list[float] = []
    for learning_rate in LEARNING_RATES:
        model = ActivationMLP(32, num_classes, activation="relu", hidden=hidden)
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
        history, _ = quick_train(
            model,
            loaders,
            1 if args.smoke else 2,
            max_steps,
            optimizer,
            nn.CrossEntropyLoss(),
        )
        final_loss = float(history[-1]["val_loss"])
        sweep_losses.append(final_loss)
        rows.append(
            {
                "section": "lr_sweep",
                "name": f"{learning_rate:.0e}",
                "metric": "final_val_loss",
                "value": final_loss,
            }
        )
        print(f"  lr {learning_rate:.0e} -> val loss {final_loss:.4f}")

    figure = output_dir / "dashboard.png"
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for (name, history), colour in zip(activation_histories.items(), PALETTE, strict=False):
        axes[0, 0].plot(
            [row["epoch"] for row in history],
            [row["train_loss"] for row in history],
            marker="o",
            color=colour,
            label=name,
        )
    axes[0, 0].set_title("Activation: training loss")
    axes[0, 0].set_xlabel("epoch")
    axes[0, 0].set_ylabel("loss")
    axes[0, 0].legend()

    for (name, norms), colour in zip(activation_norms.items(), PALETTE, strict=False):
        axes[0, 1].plot(range(1, len(norms) + 1), norms, marker="o", color=colour, label=name)
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_title("Per-layer gradient norm")
    axes[0, 1].set_xlabel("weight matrix index")
    axes[0, 1].set_ylabel("mean |gradient|")
    axes[0, 1].legend()

    for (name, history), colour in zip(optimizer_histories.items(), PALETTE, strict=False):
        axes[1, 0].plot(
            [row["epoch"] for row in history],
            [row["val_loss"] for row in history],
            marker="o",
            color=colour,
            label=name,
        )
    axes[1, 0].set_title("Optimiser: validation loss")
    axes[1, 0].set_xlabel("epoch")
    axes[1, 0].set_ylabel("loss")
    axes[1, 0].legend()

    axes[1, 1].plot(LEARNING_RATES, sweep_losses, marker="o", color=PALETTE[0])
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_title("Learning-rate sweep")
    axes[1, 1].set_xlabel("learning rate (log)")
    axes[1, 1].set_ylabel("final validation loss")
    best = LEARNING_RATES[int(min(range(len(sweep_losses)), key=lambda i: sweep_losses[i]))]
    axes[1, 1].annotate(
        f"best {best:.0e}", (best, min(sweep_losses)), xytext=(6, 8), textcoords="offset points"
    )
    fig.suptitle("Activation, loss and optimiser experiments")
    print(f"\nDashboard: {save_figure(fig, figure)}")

    activation_figure = viz.plot_activation_functions(output_dir / "activations.png")
    print(f"Activation shapes: {activation_figure}")

    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "name", "metric", "value"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Results: {csv_path}")
    print(f"Gradient layers inspected: {', '.join(gradient_names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
