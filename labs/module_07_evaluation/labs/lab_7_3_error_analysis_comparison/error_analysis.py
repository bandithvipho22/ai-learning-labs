"""Lesson 7.3 lab: find the patterns in mistakes and compare models fairly.

Run from the module folder::

    python labs/lab_7_3_error_analysis_comparison/error_analysis.py

The lab creates a five-class synthetic prediction file, a weaker comparison
model, an error gallery, a tag sheet, bootstrap intervals, McNemar's test and
the complete Markdown plus HTML evaluation report.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from evaltk.compare import accuracy_ci, macro_f1_ci, mcnemar_test, paired_bootstrap
from evaltk.errors import confident_mistakes, summarise_tags, write_error_tags
from evaltk.plots import plot_error_gallery, plot_tag_summary
from evaltk.predictions import (
    degrade_predictions,
    load_predictions,
    make_synthetic_predictions,
    save_predictions,
)
from evaltk.report import build_report

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("lab_7_3")


def main(argv: list[str] | None = None) -> int:
    """Run the error analysis and comparison lab."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Error analysis and model comparison lab.")
    parser.add_argument("--pred", type=Path, help="Optional predictions.npz.")
    parser.add_argument("--out", type=Path, default=MODULE_ROOT / "outputs" / "lab_7_3")
    parser.add_argument("--boot", type=int, default=1000, help="Bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.pred is not None:
        predictions = load_predictions(args.pred)
        pred_path = args.pred
    else:
        predictions = make_synthetic_predictions(
            n_per_class=50,
            classes=("cat", "dog", "bird", "rabbit", "hamster"),
            accuracy=0.76,
            seed=args.seed,
        )
        pred_path = save_predictions(
            args.out / "predictions.npz",
            y_true=predictions.y_true,
            y_pred=predictions.y_pred,
            probs=predictions.probs,
            classes=predictions.classes,
            files=predictions.files,
            meta=predictions.meta,
        )

    weaker = degrade_predictions(predictions, flip_fraction=0.14, seed=args.seed + 1)
    weaker_path = save_predictions(
        args.out / "weaker_predictions.npz",
        y_true=weaker.y_true,
        y_pred=weaker.y_pred,
        probs=weaker.probs,
        classes=weaker.classes,
        files=weaker.files,
        meta=weaker.meta,
    )

    mistakes = confident_mistakes(predictions)
    top = mistakes.head(8)[["rank", "file", "true", "predicted", "confidence"]].copy()
    top["confidence"] = top["confidence"].round(3)
    print(f"\n{predictions.meta.get('model', 'Model')}: {len(mistakes)} mistakes")
    print("Most confident mistakes (review these first):")
    print(top.to_string(index=False))
    gallery = plot_error_gallery(mistakes.head(12), args.out / "error_gallery.png")
    print(f"\nGallery: {gallery}")

    tag_path = write_error_tags(predictions, args.out / "error_tags.csv", top_k=40)
    tags = summarise_tags(tag_path)
    chart = plot_tag_summary(tags, args.out / "error_tag_summary.png")
    print("\nAutomatic first-pass tags (edit error_tags.csv after human review):")
    print(tags.round(3).to_string(index=False))
    print(f"Tag chart: {chart}")

    accuracy = accuracy_ci(predictions, n_boot=args.boot, seed=args.seed)
    macro = macro_f1_ci(predictions, n_boot=args.boot, seed=args.seed)
    print(
        f"\nAccuracy {accuracy['estimate']:.3f} "
        f"(95% CI {accuracy['lo']:.3f} to {accuracy['hi']:.3f})"
    )
    print(f"Macro F1 {macro['estimate']:.3f} (95% CI {macro['lo']:.3f} to {macro['hi']:.3f})")

    paired_accuracy = paired_bootstrap(
        predictions, weaker, metric="accuracy", n_boot=args.boot, seed=args.seed
    )
    paired_macro = paired_bootstrap(
        predictions, weaker, metric="macro_f1", n_boot=args.boot, seed=args.seed
    )
    mcnemar = mcnemar_test(predictions, weaker)
    print(
        f"\nPaired accuracy difference {paired_accuracy['difference']:+.3f} "
        f"(95% CI {paired_accuracy['lo']:+.3f} to {paired_accuracy['hi']:+.3f}, "
        f"p={paired_accuracy['p_value']:.4f}). {paired_accuracy['conclusion']}"
    )
    print(
        f"Paired macro-F1 difference {paired_macro['difference']:+.3f} "
        f"(95% CI {paired_macro['lo']:+.3f} to {paired_macro['hi']:+.3f})."
    )
    p_label = "p < 0.0001" if mcnemar["p_value"] < 0.0001 else f"p={mcnemar['p_value']:.4f}"
    print(f"McNemar ({mcnemar['method']}): b={mcnemar['b']}, c={mcnemar['c']}, {p_label}.")

    result = build_report(
        pred_path,
        args.out / "reports",
        model_name=str(predictions.meta.get("model", "Practice model")),
        compare_path=weaker_path,
        compare_name="Weaker baseline",
        n_boot=args.boot,
        seed=args.seed,
        force=True,
        gallery_size=12,
        goal=(
            "Practice the full evaluation loop: measure, inspect confident mistakes, group "
            "them into patterns, compare two models with uncertainty and document limits."
        ),
    )

    cost = result.comparison[["model", "parameters", "ms_per_image", "size_mb"]].copy()
    print("\nCost table (same test set):")
    print(cost.to_string(index=False))
    print("\nGenerated report:")
    print(f"  Markdown: {result.report_md}")
    print(f"  HTML:     {result.report_html}")
    print(f"  Figures:  {len(result.figures)} files in {result.out_dir / 'figures'}")
    print(
        "\nOpen the HTML report and read the six sections in order. Then replace the "
        "synthetic predictions with your Module 6 model and rerun."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
