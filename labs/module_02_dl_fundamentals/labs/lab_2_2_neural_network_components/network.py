"""Lab 2.2 CLI (Part 2) - a two-hidden-layer MLP in NumPy, checked against PyTorch."""

from __future__ import annotations

import argparse

import numpy as np
from dlfund.components import NetworkLabConfig, compare_numpy_and_torch, run_network_demo
from dlfund.count import format_parameter_table
from labkit import PRECISIONS


def numpy_vs_torch() -> float:
    """Compare a NumPy forward pass with the equivalent copied PyTorch module."""
    parity = compare_numpy_and_torch()
    print("NumPy output:\n", np.round(parity.numpy_output, 5))
    print("PyTorch output:\n", np.round(parity.torch_output, 5))
    print(f"Maximum absolute difference: {parity.max_abs_diff:.2e}")
    return parity.max_abs_diff


def main(argv: list[str] | None = None) -> int:
    """Run the equality check, parameter table, short training and diagram."""
    parser = argparse.ArgumentParser(
        description="NumPy==PyTorch check, parameter count and MLP run."
    )
    parser.add_argument("--epochs", type=int, default=2, help="Training epochs (default: 2).")
    parser.add_argument("--per-class", type=int, default=20, help="Images per class (default: 20).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=5e-3, help="Learning rate (default: 5e-3).")
    parser.add_argument("--seed", type=int, default=11, help="Random seed (default: 11).")
    parser.add_argument(
        "--real-data", action="store_true", help="Use CIFAR-10 instead of synthetic shapes."
    )
    parser.add_argument("--device", default=None, help="Force cpu, cuda or mps (default: auto).")
    parser.add_argument("--precision", choices=list(PRECISIONS), default="auto")
    parser.add_argument("--out", default=None, help="Explicit output directory.")
    args = parser.parse_args(argv)

    config = NetworkLabConfig(
        smoke=not args.real_data,
        per_class=args.per_class,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
    )
    result = run_network_demo(config, out_dir=args.out, console=False)

    print("== 1. NumPy forward pass versus PyTorch ==")
    print("NumPy output:\n", np.round(result.parity.numpy_output, 5))
    print("PyTorch output:\n", np.round(result.parity.torch_output, 5))
    print(f"Maximum absolute difference: {result.parity.max_abs_diff:.2e}")
    print("Forward passes agree:", result.parity.agrees)

    print("\n== 2. PyTorch MLP parameters per layer ==")
    print(format_parameter_table(result.parameter_rows, title="MLP(32x32x3 -> 256 -> 128 -> 5)"))

    print("\n== 3. Short training run (synthetic data) ==")
    tr = result.train_result
    print(
        f"device={tr.device} ({tr.precision}), seconds={tr.seconds:.2f}, val_acc={tr.val_accuracy:.1%}"
    )
    for row in tr.history:
        print(
            f"  epoch {int(row['epoch'])}: train {row['train_loss']:.3f}, "
            f"val {row['val_loss']:.3f}, acc {row['val_accuracy']:.1%}"
        )

    print("\n== 4. Artifacts ==")
    print("Run dir        :", result.run_dir)
    print("Run summary    :", result.summary_path)
    print("Network diagram:", result.diagram_figure)
    print("Training curves:", result.curves_figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
