"""Lab 8.1 - regularisation ablation on a tiny synthetic image dataset.

Run from the module root::

    python labs/lab_8_1_overfit_leakage/regularisation_ablation.py --smoke
    python labs/lab_8_1_overfit_leakage/regularisation_ablation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.regularisation import ensure_synthetic_dataset, run_ablation  # noqa: E402


def main() -> int:
    """Train five recipes and print the generalisation-gap table."""
    from labkit import load_yaml, simulate_memory_limit

    config = load_yaml(MODULE_ROOT / "configs" / "regularisation.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="tiny subset and one epoch")
    parser.add_argument("--out", default=None)
    parser.add_argument("--per-class", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="Cap CUDA memory as if the GPU had 8 GB.",
    )
    args = parser.parse_args()
    if args.simulate_8gb:
        simulate_memory_limit(8.0)

    smoke_config = config.get("smoke", {})
    dataset_config = config["dataset"]
    training_config = config["training"]
    per_class = args.per_class or (
        smoke_config.get("per_class", 12) if args.smoke else dataset_config.get("per_class", 40)
    )
    epochs = args.epochs or (
        smoke_config.get("epochs", 1) if args.smoke else training_config.get("epochs", 4)
    )
    image_size = args.image_size or (
        smoke_config.get("image_size", 48) if args.smoke else dataset_config.get("image_size", 64)
    )
    batch_size = args.batch_size or (
        smoke_config.get("batch_size", 8) if args.smoke else training_config.get("batch_size", 16)
    )
    seed = args.seed if args.seed is not None else config.get("seed", 42)
    out_dir = Path(args.out) if args.out else MODULE_ROOT / "outputs" / "lab_8_1_regularisation"

    data_root = MODULE_ROOT / "data" / ("regularisation_smoke" if args.smoke else "regularisation")
    ensure_synthetic_dataset(data_root, per_class=per_class, size=image_size, seed=seed)
    result = run_ablation(
        data_root,
        out_dir,
        variants=config["variants"],
        epochs=epochs,
        image_size=image_size,
        batch_size=batch_size,
        seed=seed,
        config={
            "smoke": args.smoke,
            "per_class": per_class,
            "image_size": image_size,
            "epochs": epochs,
            "batch_size": batch_size,
        },
    )

    print("variant             epochs  train acc  val acc     gap")
    for row in result["results"]:
        print(
            f"{row['variant']:<18} {row['epochs_run']:>7}  {row['train_accuracy']:>9.3f}"
            f"  {row['val_accuracy']:>7.3f}  {row['gap']:>7.3f}"
        )
    print()
    print("The gap is train accuracy minus validation accuracy.")
    print("A small dataset makes the gap noisy; that is why the test split is separate.")
    print(f"Table:  {result['paths']['table']}")
    print(f"Curves: {result['paths']['curves']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
