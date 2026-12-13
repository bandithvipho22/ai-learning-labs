"""Lab 6.2: architecture, parameter counting and the learning process.

The script has three parts:

1. an MLP written as an ``nn.Module`` plus a parameter-count table,
2. the four-step training loop written out explicitly,
3. the reusable engine with checkpoints, curves and a run summary.

Run::

    python labs/lab_6_2_architecture_learning_process/architecture.py --smoke
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT / "src"))

from cnnlab import engine, viz  # noqa: E402
from cnnlab.data import imagefolder_bundle, make_loaders  # noqa: E402
from cnnlab.models import SmallCNN, count_parameters, count_trainable_parameters  # noqa: E402
from labkit import (  # noqa: E402
    make_synthetic_imagefolder,
    peak_memory_gb,
    set_seed,
    write_run_summary,
)


class MLP(nn.Module):
    """The handbook's first network: flatten, hidden layer, logits.

    Args:
        image_size: Square input side length.
        hidden: Number of hidden units.
        num_classes: Number of output logits.
    """

    def __init__(self, image_size: int = 32, hidden: int = 128, num_classes: int = 2) -> None:
        super().__init__()
        in_features = 3 * image_size * image_size
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits."""
        return self.net(x)


def parameter_table() -> None:
    """Print parameter counts for several hidden widths and check the handbook."""
    print("\n== Parameter count table (3x32x32 input, 2 classes) ==")
    print(f"{'hidden':>8}{'manual formula':>32}{'model.parameters':>20}")
    for hidden in (64, 128, 256):
        model = MLP(image_size=32, hidden=hidden, num_classes=2)
        manual = (3 * 32 * 32 * hidden + hidden) + (hidden * 2 + 2)
        actual = count_parameters(model)
        assert manual == actual
        print(f"{hidden:>8}{manual:>32,}{actual:>20,}")
    handbook = MLP(image_size=32, hidden=128, num_classes=2)
    print(f"\nHandbook example with hidden=128: {count_parameters(handbook):,} parameters")
    assert count_parameters(handbook) == 393_602


def explicit_four_step_loop(steps: int = 8) -> None:
    """Train one fixed batch with the four steps written out in full."""
    print("\n== The four-step learning loop, step by step ==")
    torch.manual_seed(42)
    images = torch.randn(16, 3, 32, 32)
    labels = torch.randint(0, 2, (16,))
    model = MLP(image_size=32, hidden=128, num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    first = last = 0.0
    for step in range(steps):
        logits = model(images)  # 1. forward pass
        loss = criterion(logits, labels)  # 2. measure the error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()  # 3. backward pass: gradients
        optimizer.step()  # 4. update every weight
        if step == 0:
            first = float(loss.item())
        last = float(loss.item())
    print(f"  first loss {first:.4f} -> last loss {last:.4f} after {steps} steps")
    print("  forward -> loss -> backward -> update. The optimiser updates; backprop only computes.")


def engine_demo(output_dir: Path, epochs: int, max_steps: int | None) -> None:
    """Train SmallCNN with the reusable engine and inspect the artefacts."""
    print("\n== Reusable engine ==")
    data_root = output_dir / "synthetic_data"
    make_synthetic_imagefolder(data_root, classes=["cat", "dog", "bird"], per_class=12, size=48)
    bundle = imagefolder_bundle(data_root, image_size=32)
    loaders = make_loaders(bundle, batch_size=8, num_workers=0, seed=42)
    model = SmallCNN(num_classes=3, image_size=32, dropout=0.1, base_channels=4, hidden=16)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=1
    )
    run_dir = output_dir / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    result = engine.fit(
        model,
        loaders,
        criterion,
        optimizer,
        torch.device("cpu"),
        epochs=epochs,
        run_dir=run_dir,
        scheduler=scheduler,
        early_stopping_patience=3,
        use_amp=False,
        max_steps=max_steps,
        class_names=bundle.class_names,
        config={"lab": "6.2", "epochs": epochs},
    )
    test_metrics, predictions, targets = engine.evaluate(
        model,
        loaders["test"],
        criterion,
        torch.device("cpu"),
        use_amp=False,
        return_predictions=True,
    )
    assert predictions is not None and targets is not None
    print(f"  trainable parameters: {count_trainable_parameters(model):,}")
    print(f"  best epoch: {result.best_epoch} | val loss {result.best_val_loss:.4f}")
    print(f"  test loss {test_metrics.loss:.4f} | test accuracy {test_metrics.accuracy:.3f}")

    reloaded = SmallCNN(num_classes=3, image_size=32, dropout=0.1, base_channels=4, hidden=16)
    payload = engine.load_checkpoint(run_dir / "best.pt", reloaded)
    reloaded.eval()
    with torch.inference_mode():
        first = model(loaders["test"].dataset[0][0].unsqueeze(0)).argmax(dim=1)
        again = reloaded(loaders["test"].dataset[0][0].unsqueeze(0)).argmax(dim=1)
    print(
        f"  checkpoint epoch {payload['epoch']} reloads safely "
        f"(weights_only=True); prediction {first.item()} == {again.item()}"
    )
    curves = viz.plot_learning_curves(result.history, run_dir / "learning_curves.png", "Lab 6.2")
    summary_path = write_run_summary(
        run_dir,
        device="cpu",
        peak_memory_gb=peak_memory_gb(),
        batch_size=8,
        image_size=32,
        epochs=len(result.history),
        seconds=round(time.perf_counter() - started, 3),
        metrics={
            "best_val_loss": result.best_val_loss,
            "best_val_accuracy": result.best_val_accuracy,
            "test_loss": test_metrics.loss,
            "test_accuracy": test_metrics.accuracy,
        },
        config={"lab": "6.2", "epochs": epochs},
        extra={"trainable_parameters": count_trainable_parameters(model)},
    )
    print(f"  history      : {run_dir / 'history.csv'}")
    print(f"  best weights : {run_dir / 'best.pt'}")
    print(f"  curves       : {curves}")
    print(f"  summary      : {summary_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Architecture and learning-loop lab")
    parser.add_argument("--smoke", action="store_true", help="one epoch, two steps")
    parser.add_argument("--epochs", type=int, default=3, help="engine epochs")
    parser.add_argument(
        "--output-dir",
        default=str(MODULE_ROOT / "outputs" / "lab_6_2"),
        help="output folder",
    )
    args = parser.parse_args(argv)
    set_seed(42)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parameter_table()
    explicit_four_step_loop(steps=8)
    epochs = 1 if args.smoke else args.epochs
    max_steps = 2 if args.smoke else None
    engine_demo(output_dir, epochs, max_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
