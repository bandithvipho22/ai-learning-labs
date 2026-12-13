"""Lab 8.1 - underfit, good fit and overfit on the same points.

Run from the module root::

    python labs/lab_8_1_overfit_leakage/overfit_demo.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.regularisation import polynomial_curve_demo  # noqa: E402


def main() -> int:
    """Run the polynomial demonstration and print the error table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "lab_8_1"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    result = polynomial_curve_demo(args.out, seed=args.seed)
    print("fit         degree  train MSE  validation MSE  gap")
    for row in result["fits"]:
        print(
            f"{row['fit']:<11} {row['degree']:>6}  {row['train_mse']:>9.4f}"
            f"  {row['val_mse']:>14.4f}  {row['gap']:>6.4f}"
        )
    print()
    print("Underfit: both errors are high.")
    print("Good fit: validation error is close to training error.")
    print("Overfit: training error is low but validation error is much higher.")
    print(f"Figure: {result['figure']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
