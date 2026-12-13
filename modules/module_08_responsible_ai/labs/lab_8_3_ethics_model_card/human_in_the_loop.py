"""Lab 8.3 - simulate a confidence threshold for human review.

Run from the module root::

    python labs/lab_8_3_ethics_model_card/human_in_the_loop.py

The script creates 300 synthetic predictions whose confidence is correlated
with correctness, sweeps thresholds from 0.50 to 0.95, and reports how much
work goes to the reviewer and how accurate the automatic part is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.model_card import plot_review_policy, simulate_review_policy  # noqa: E402


def _synthetic_predictions(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Return confidence and correctness arrays with a realistic correlation."""
    rng = np.random.default_rng(seed)
    n = 300
    correct = rng.random(n) < 0.90
    confidence = np.clip(
        np.where(
            correct,
            rng.beta(6.0, 2.0, n),
            rng.beta(2.0, 4.0, n),
        ),
        0.05,
        0.99,
    )
    return confidence, correct


def main() -> int:
    """Sweep review thresholds, write a CSV and draw the trade-off."""
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "lab_8_3"))
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    confidence, correct = _synthetic_predictions(args.seed)
    thresholds = [round(0.50 + 0.05 * index, 2) for index in range(10)]
    rows = simulate_review_policy(confidence, correct, thresholds)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "review_policy.csv"
    pd.DataFrame(rows).to_csv(table_path, index=False)
    (out_dir / "review_policy.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    figure_path = plot_review_policy(rows, out_dir / "review_policy.png")

    print("threshold  sent to review  auto accuracy  overall after review")
    for row in rows:
        auto = f"{row['auto_accuracy']:.3f}" if row["auto_accuracy"] is not None else "n/a"
        print(
            f"{row['threshold']:>9.2f}  {row['review_share']:>14.1%}"
            f"  {auto:>13}  {row['overall_accuracy_after_review']:>21.3f}"
        )
    print()
    print("A higher threshold sends more work to people and makes the automatic part safer.")
    print("Pick the threshold with the business owner and the reviewer, then document it.")
    print(f"Table:  {table_path}")
    print(f"Figure: {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
