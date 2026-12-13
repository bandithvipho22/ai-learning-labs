"""Lab 8.2 - compare five remedies for a 95/5 class imbalance.

Run from the module root::

    python labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke
    python labs/lab_8_2_imbalance_bias/imbalance_experiment.py

The full run writes ``data/meta.csv`` and ``outputs/imbalance_demo/``. The
smoke run uses ``data/smoke`` so it never overwrites the full dataset.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.imbalance import run_imbalance_experiment  # noqa: E402


def main() -> int:
    """Train every imbalance recipe and print the honest metrics."""
    from labkit import load_yaml, simulate_memory_limit

    config = load_yaml(MODULE_ROOT / "configs" / "imbalance.yaml")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="small dataset and one epoch")
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "imbalance_demo"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fresh", action="store_true", help="delete the dataset folder first")
    parser.add_argument(
        "--simulate-8gb",
        action="store_true",
        help="Cap CUDA memory as if the GPU had 8 GB.",
    )
    args = parser.parse_args()
    if args.simulate_8gb:
        simulate_memory_limit(8.0)

    smoke = config.get("smoke", {})
    dataset = config["dataset"]
    training = config["training"]
    data_root = (
        Path(args.data) if args.data else MODULE_ROOT / "data" / ("smoke" if args.smoke else "")
    )
    if args.data:
        data_root = Path(args.data)
    elif args.smoke:
        data_root = MODULE_ROOT / "data" / "smoke"
    else:
        data_root = MODULE_ROOT / "data"
    if args.fresh and data_root.exists():
        shutil.rmtree(data_root)

    majority = smoke.get("majority", 120) if args.smoke else dataset.get("majority", 400)
    minority = smoke.get("minority", 8) if args.smoke else dataset.get("minority", 20)
    image_size = smoke.get("image_size", 40) if args.smoke else dataset.get("image_size", 48)
    epochs = args.epochs or (smoke.get("epochs", 1) if args.smoke else training.get("epochs", 3))
    batch_size = smoke.get("batch_size", 12) if args.smoke else training.get("batch_size", 16)

    result = run_imbalance_experiment(
        data_root=data_root,
        out_dir=args.out,
        variants=config["variants"],
        epochs=epochs,
        image_size=image_size,
        batch_size=batch_size,
        learning_rate=training.get("learning_rate", 1e-3),
        seed=config.get("seed", 42),
        majority=majority,
        minority=minority,
    )

    print("variant             accuracy  macro-F1  minority recall")
    for row in result["table"]:
        print(
            f"{row['variant']:<18} {row['accuracy']:>8.3f}  {row['macro_f1']:>8.3f}"
            f"  {row['minority_recall']:>15.3f}"
        )
    print()
    print("A 95% accurate model can still miss most rare cases.")
    print("Judge the remedies by minority recall and macro-F1, not accuracy alone.")
    print(f"Predictions: {result['paths']['predictions']}")
    print(f"Metadata:    {result['paths']['meta']}")
    print(f"Figure:      {result['paths']['figure']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
