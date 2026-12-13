"""Lab 8.1 - demonstrate that leakage inflates accuracy.

Run from the module root::

    python labs/lab_8_1_overfit_leakage/leakage_experiment.py

The leaky split puts near-identical copies in train and test and fits
normalisation on all images. The clean split keeps whole groups on one side and
fits normalisation on training data only. The same nearest-neighbour classifier
is used in both cases.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.leakage import run_leakage_ab  # noqa: E402


def main() -> int:
    """Run the A/B leakage experiment and print the accuracy gap."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "lab_8_1"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-class", type=int, default=14)
    args = parser.parse_args()

    result = run_leakage_ab(args.out, seed=args.seed, n_per_class=args.per_class)
    print("Split    Train images  Test images  Accuracy  Normalisation")
    print(
        f"Leaky    {result['leaky']['train_images']:>12}  {result['leaky']['test_images']:>11}"
        f"  {result['leaky']['accuracy']:>8.2f}  {result['leaky']['normalisation']}"
    )
    print(
        f"Clean    {result['clean']['train_images']:>12}  {result['clean']['test_images']:>11}"
        f"  {result['clean']['accuracy']:>8.2f}  {result['clean']['normalisation']}"
    )
    print()
    print(f"Inflation from leakage: +{result['inflation']:.2f} accuracy points.")
    print("The clean number is the honest estimate. Fix the split, not the classifier.")
    print(f"Figure: {Path(args.out) / 'leakage_ab.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
