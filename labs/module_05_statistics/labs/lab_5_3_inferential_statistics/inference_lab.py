"""Lesson 5.3 lab: tests, correlation, bootstrap intervals and comparison.

Run from the module folder::

    python labs/lab_5_3_inferential_statistics/inference_lab.py

The lab uses ``data/pets_mini`` when it exists and otherwise builds a small
synthetic dataset. It always writes a summary and two figures under
``outputs/lab_5_3``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from labkit import make_synthetic_imagefolder
from labkit.plotting import save_figure, set_style

from imgstats.features import extract_features
from imgstats.inference import (
    bootstrap_accuracy_ci,
    cohens_d,
    compare_models,
    correlation_matrix,
    load_predictions,
    mannwhitney,
    multiple_testing_demo,
    welch_ttest,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("lab_5_3")


def _plot_correlations(frame: pd.DataFrame, out: Path) -> Path:
    """Pearson and Spearman heatmaps side by side."""
    columns = ["width", "height", "brightness", "sharpness"]
    pearson = correlation_matrix(frame, columns, method="pearson")
    spearman = correlation_matrix(frame, columns, method="spearman")
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, matrix, title in (
        (axes[0], pearson, "Pearson (linear)"),
        (axes[1], spearman, "Spearman (ranks)"),
    ):
        axis.imshow(matrix.to_numpy(), vmin=-1.0, vmax=1.0, cmap="coolwarm")
        axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
        axis.set_yticks(range(len(matrix.index)), matrix.index)
        for row in range(len(matrix.index)):
            for column in range(len(matrix.columns)):
                value = float(matrix.iloc[row, column])
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=9)
        axis.set_title(title)
    fig.text(
        0.5,
        0.01,
        "Colour scale: blue = -1, white = 0, red = +1",
        ha="center",
        fontsize=9,
    )
    return save_figure(fig, out / "correlation_heatmaps.png")


def _write_fallback_predictions(path: Path, seed: int = 11) -> pd.DataFrame:
    """Create a small predictions CSV when the provided sample is missing."""
    generator = np.random.default_rng(seed)
    rows = []
    for index in range(240):
        truth = "cat" if index % 2 == 0 else "dog"
        correct = generator.random() < 0.85
        predicted = truth if correct else ("dog" if truth == "cat" else "cat")
        rows.append(
            {"file": f"test/{truth}/{truth}_{index:04d}.png", "y_true": truth, "y_pred": predicted}
        )
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def _format_p(value: float) -> str:
    """Format a p-value for the console table."""
    return "<0.0001" if value < 0.0001 else f"{value:.4f}"


def _pick_two_classes(frame: pd.DataFrame) -> tuple[str, str]:
    """Return the two largest classes; raise a clear error when there is one."""
    counts = frame["label"].value_counts()
    if len(counts) < 2:
        raise ValueError("the lab needs at least two classes")
    return str(counts.index[0]), str(counts.index[1])


def main(argv: list[str] | None = None) -> int:
    """Run the Lesson 5.3 analysis."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Inference lab: tests, intervals and comparison.")
    parser.add_argument("--data", type=Path, default=MODULE_ROOT / "data" / "pets_mini")
    parser.add_argument("--out", type=Path, default=MODULE_ROOT / "outputs" / "lab_5_3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--boot", type=int, default=5000, help="Bootstrap resamples.")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    data = args.data
    if not data.is_dir():
        data = args.out / "synthetic_images"
        logger.info("Dataset missing; creating synthetic images in %s", data)
        make_synthetic_imagefolder(
            data,
            classes=("cat", "dog"),
            per_class=12,
            size=64,
            splits=(0.6, 0.2, 0.2),
            seed=args.seed,
        )

    frame = extract_features(data, limit=150, seed=args.seed)
    first, second = _pick_two_classes(frame)
    cat = frame.loc[frame["label"] == first]
    dog = frame.loc[frame["label"] == second]

    rows = []
    for feature in ("brightness", "sharpness"):
        welch = welch_ttest(
            cat[feature], dog[feature], label_a=first, label_b=second, feature=feature
        )
        rank = mannwhitney(
            cat[feature], dog[feature], label_a=first, label_b=second, feature=feature
        )
        d_value = cohens_d(cat[feature], dog[feature])
        rows.append(
            {
                "feature": feature,
                "mean_a": round(welch["mean_a"], 2),
                "mean_b": round(welch["mean_b"], 2),
                "difference": round(welch["difference"], 2),
                "t": round(welch["t"], 3),
                "p_welch": _format_p(welch["p_value"]),
                "p_mannwhitney": _format_p(rank["p_value"]),
                "cohens_d": round(d_value, 2),
            }
        )
        print(f"\n{feature}: {welch['interpretation']}")
        print(f"Rank check: {rank['interpretation']}")

    test_table = pd.DataFrame(rows)
    print("\nTest table:")
    print(test_table.to_string(index=False))

    correlation_figure = _plot_correlations(frame, args.out)
    print(f"\nCorrelation figure: {correlation_figure}")

    predictions_path = MODULE_ROOT / "data" / "sample_predictions.csv"
    if predictions_path.is_file():
        predictions = load_predictions(predictions_path)
    else:
        logger.warning("Sample predictions missing; writing a fallback copy.")
        predictions = _write_fallback_predictions(predictions_path)
    correctness = (predictions["y_true"] == predictions["y_pred"]).astype(int).to_numpy()
    interval = bootstrap_accuracy_ci(correctness, n_boot=args.boot, seed=args.seed)
    print(
        f"\nAccuracy {interval['estimate']:.3f} "
        f"(95% CI {interval['lo']:.3f} to {interval['hi']:.3f}, {args.boot} resamples)"
    )

    classes = sorted(predictions["y_true"].unique())
    generator = np.random.default_rng(args.seed)
    weaker = predictions.copy()
    flips = generator.random(len(weaker)) < 0.12
    for index in np.flatnonzero(flips):
        truth = weaker.at[index, "y_true"]
        alternatives = [name for name in classes if name != truth]
        weaker.at[index, "y_pred"] = alternatives[0]
    comparison = compare_models(predictions, weaker, n_boot=args.boot, seed=args.seed)
    print(
        f"Model A {comparison['accuracy_a']:.3f} vs Model B {comparison['accuracy_b']:.3f}; "
        f"difference {comparison['difference']:+.3f} "
        f"(95% CI {comparison['lo']:+.3f} to {comparison['hi']:+.3f}); "
        f"p={comparison['p_value']:.4f}. {comparison['conclusion']}"
    )

    testing = multiple_testing_demo(n_tests=20, sample_size=60, seed=1)
    print(
        f"\nMultiple testing: {testing['false_positives']} of {testing['n_tests']} null tests "
        f"were significant at alpha=0.05 (expected {testing['expected_false_positives']:.1f}). "
        f"Bonferroni threshold {testing['bonferroni_threshold']:.4f}, "
        f"{testing['significant_after_correction']} survive."
    )

    summary_path = args.out / "lab_5_3_summary.md"
    summary_path.write_text(
        "# Lesson 5.3 results\n\n"
        f"Classes compared: **{first}** and **{second}**. Seed: {args.seed}.\n\n"
        "## Tests\n\n"
        f"{test_table.to_string(index=False)}\n\n"
        f"Bootstrap accuracy: {interval['estimate']:.3f} "
        f"(95% CI {interval['lo']:.3f} to {interval['hi']:.3f}).\n\n"
        "## Model comparison\n\n"
        f"Model A accuracy {comparison['accuracy_a']:.3f}, Model B accuracy "
        f"{comparison['accuracy_b']:.3f}. Paired difference "
        f"{comparison['difference']:+.3f} (95% CI {comparison['lo']:+.3f} to "
        f"{comparison['hi']:+.3f}, bootstrap p={comparison['p_value']:.4f}). "
        f"{comparison['conclusion']}\n\n"
        "## Multiple testing\n\n"
        f"{testing['false_positives']} false positives in {testing['n_tests']} null tests. "
        f"The Bonferroni threshold is {testing['bonferroni_threshold']:.4f}; "
        f"{testing['significant_after_correction']} results survive the correction.\n\n"
        "## Figures\n\n"
        f"- `{correlation_figure.name}`\n",
        encoding="utf-8",
    )
    print(f"\nSummary: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
