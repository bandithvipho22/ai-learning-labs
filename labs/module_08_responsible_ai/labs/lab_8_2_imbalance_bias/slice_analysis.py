"""Lab 8.2 - slice test errors by camera and lighting.

Run from the module root after the imbalance experiment::

    python labs/lab_8_2_imbalance_bias/slice_analysis.py

The default paths are ``outputs/imbalance_demo/predictions.csv`` and
``data/meta.csv``. Every slice shows its accuracy, sample count and 95% Wilson
interval. A gap larger than ten points is flagged.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.slices import (  # noqa: E402
    compute_slice_metrics,
    merge_predictions_with_metadata,
    plot_slice_accuracy,
    render_slice_table,
)


def main() -> int:
    """Join predictions with metadata, compute slices and draw error bars."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predictions",
        default=str(MODULE_ROOT / "outputs" / "imbalance_demo" / "predictions.csv"),
    )
    parser.add_argument("--meta", default=str(MODULE_ROOT / "data" / "meta.csv"))
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "lab_8_2"))
    parser.add_argument("--gap-threshold", type=float, default=0.10)
    args = parser.parse_args()

    predictions_path = Path(args.predictions)
    meta_path = Path(args.meta)
    if not predictions_path.exists() or not meta_path.exists():
        print("Missing input files. Run the imbalance experiment first:")
        print("  python labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke")
        print(f"Looked for: {predictions_path} and {meta_path}")
        return 2

    merged = merge_predictions_with_metadata(predictions_path, meta_path)
    result = compute_slice_metrics(
        merged["y_true"],
        merged["y_pred"],
        merged,
        gap_threshold=args.gap_threshold,
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / "slice_metrics.md"
    table_path.write_text(render_slice_table(result), encoding="utf-8")
    figure_path = plot_slice_accuracy(result, out_dir / "slice_accuracy.png")

    print(f"Overall: {result['overall']['accuracy']:.1%} on {result['overall']['count']} images")
    print(render_slice_table(result))
    print()
    for column, gap in result["gaps"].items():
        state = "FLAGGED - investigate" if result["flagged"][column] else "within threshold"
        print(f"{column}: gap {gap:.2f} ({state})")
    print()
    print("Show the count with every score. A perfect score on four images is weak evidence.")
    print(f"Table:  {table_path}")
    print(f"Figure: {figure_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
