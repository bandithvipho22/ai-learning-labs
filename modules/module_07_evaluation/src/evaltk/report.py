"""Generate the evaluation report in Markdown and HTML.

The report is built from data, never typed by hand. It follows the six sections
the handbook asks for: goal and data, metrics with intervals, confusion
matrices, error analysis, model comparison, and limitations.

A :class:`TestSetGuard` records every test-set evaluation in the output folder.
Running the report again without ``force=True`` raises an error, because a test
set stops being a fair test once it guides decisions.
"""

from __future__ import annotations

import html
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from labkit import sha256_file, write_run_summary
from labkit.io import load_json, save_json, utc_timestamp

from evaltk.calibration import calibration_summary
from evaltk.compare import (
    accuracy_ci,
    comparison_table,
    macro_f1_ci,
    mcnemar_test,
    paired_bootstrap,
)
from evaltk.errors import (
    confident_mistakes,
    error_patterns,
    summarise_tags,
    write_error_tags,
)
from evaltk.metrics import (
    confidence_sweep,
    confusion_counts,
    majority_baseline,
    metric_summary,
    most_confused_pairs,
    ranking_metrics,
    threshold_sweep,
)
from evaltk.plots import (
    plot_class_metrics,
    plot_confidence_sweep,
    plot_confusion,
    plot_error_gallery,
    plot_model_comparison,
    plot_pr_curve,
    plot_reliability,
    plot_roc_curve,
    plot_tag_summary,
    plot_threshold_sweep,
    save_table_csv,
)
from evaltk.predictions import PredictionSet, load_predictions

logger = logging.getLogger(__name__)

Block = tuple[str, Any]


class TestSetAlreadyUsedError(RuntimeError):
    """Raised when a test set would be evaluated a second time without force."""


class TestSetGuard:
    """Persist a short history of test-set evaluations.

    Args:
        path: JSON file that stores the history.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def history(self) -> list[dict[str, Any]]:
        """Return previous evaluations, or an empty list."""
        if not self.path.is_file():
            return []
        data = load_json(self.path)
        entries = data.get("evaluations", []) if isinstance(data, dict) else []
        return [entry for entry in entries if isinstance(entry, dict)]

    def check(
        self,
        fingerprint: str,
        model_name: str,
        force: bool = False,
    ) -> dict[str, Any]:
        """Record an evaluation or refuse a repeated one.

        Args:
            fingerprint: SHA-256 hash of the prediction file.
            model_name: Human-readable model name.
            force: Allow a repeated evaluation and record that it was forced.

        Returns:
            Dictionary with the number of evaluations and the full history.

        Raises:
            TestSetAlreadyUsedError: If the test set was used before and
                ``force`` is false.
        """
        entries = self.history()
        if entries and not force:
            raise TestSetAlreadyUsedError(
                f"This test set was already evaluated {len(entries)} time(s) in "
                f"{self.path.parent}. Running the final report again turns the test set "
                "into a validation set. Pass --force only when you intentionally repeat "
                "the final evaluation, for example after fixing a reporting bug."
            )
        entries.append(
            {
                "used_utc": utc_timestamp(),
                "model": str(model_name),
                "prediction_sha256": fingerprint,
                "forced": bool(entries),
            }
        )
        save_json(
            self.path,
            {"updated_utc": utc_timestamp(), "evaluations": entries},
        )
        return {
            "count": len(entries),
            "forced": bool(len(entries) > 1),
            "history": entries,
        }


@dataclass
class ReportResult:
    """Paths and numbers produced by :func:`build_report`.

    Attributes:
        out_dir: Report folder.
        report_md: Markdown report.
        report_html: Standalone HTML report with relative figures.
        figures: Every generated figure.
        metrics: Headline metric dictionary.
        comparison: Comparison table, including the majority baseline.
        guard: Test-set guard record.
    """

    out_dir: Path
    report_md: Path
    report_html: Path
    figures: list[Path] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    comparison: pd.DataFrame = field(default_factory=pd.DataFrame)
    guard: dict[str, Any] = field(default_factory=dict)


def _align_classes(predictions: PredictionSet, classes: list[str] | None) -> PredictionSet:
    """Reorder probability columns to the requested class order."""
    if classes is None:
        return predictions
    requested = [str(name) for name in classes]
    if len(requested) != len(predictions.classes) or set(requested) != set(predictions.classes):
        raise ValueError(
            f"classes {requested} do not match the prediction file classes {predictions.classes}"
        )
    if requested == predictions.classes:
        return predictions
    order = [predictions.classes.index(name) for name in requested]
    return PredictionSet(
        y_true=predictions.y_true,
        y_pred=predictions.y_pred,
        probs=predictions.probs[:, order],
        classes=requested,
        files=predictions.files,
        meta=predictions.meta,
    )


def _majority_predictions(predictions: PredictionSet) -> PredictionSet:
    """Build a prediction set that always answers the most common class."""
    counts = pd.Series(predictions.y_true).value_counts()
    label = str(counts.index[0])
    rows = len(predictions)
    probs = np.zeros((rows, len(predictions.classes)), dtype=float)
    probs[:, predictions.class_to_index[label]] = 1.0
    return PredictionSet(
        y_true=predictions.y_true,
        y_pred=np.asarray([label] * rows),
        probs=probs,
        classes=list(predictions.classes),
        files=list(predictions.files),
        meta={
            "model": "Majority baseline",
            "parameters": 0,
            "ms_per_image": 0.01,
            "size_mb": 0.0,
        },
    )


def _cell(value: Any) -> str:
    """Escape a value for a Markdown table cell."""
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def render_markdown(title: str, blocks: list[Block]) -> str:
    """Render report blocks as GitHub-flavoured Markdown.

    Args:
        title: Document title.
        blocks: Structured heading, paragraph, table, image and code blocks.

    Returns:
        Markdown text ending with a newline.
    """
    lines = [f"# {title}", ""]
    for kind, payload in blocks:
        if kind == "h2":
            lines.extend([f"## {payload}", ""])
        elif kind == "h3":
            lines.extend([f"### {payload}", ""])
        elif kind == "p":
            lines.extend([str(payload), ""])
        elif kind == "bullets":
            lines.extend(f"- {item}" for item in payload)
            lines.append("")
        elif kind == "table":
            headers = payload["headers"]
            rows = payload["rows"]
            lines.append("| " + " | ".join(_cell(header) for header in headers) + " |")
            lines.append("|" + "|".join("---" for _ in headers) + "|")
            for row in rows:
                lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
            lines.append("")
        elif kind == "image":
            lines.extend([f"![{payload['caption']}]({payload['path']})", ""])
            lines.extend([f"*{payload['caption']}*", ""])
        elif kind == "code":
            lines.extend([f"```{payload.get('language', 'text')}", payload["text"], "```", ""])
        else:
            raise ValueError(f"unknown report block: {kind}")
    return "\n".join(lines).rstrip() + "\n"


def render_html(title: str, blocks: list[Block], subtitle: str = "") -> str:
    """Render report blocks as a self-contained HTML page.

    Figures are referenced with relative paths, so keep the HTML file next to
    its ``figures/`` folder.

    Args:
        title: Document title.
        blocks: Same blocks used for the Markdown report.
        subtitle: Small line under the title.

    Returns:
        A complete HTML document.
    """
    style = """
    :root { color-scheme: light; }
    body { font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
           max-width: 960px; margin: 2rem auto; padding: 0 1.2rem; color: #1d2733;
           line-height: 1.55; background: #ffffff; }
    h1 { font-size: 1.9rem; border-bottom: 3px solid #1f4e79; padding-bottom: .4rem; }
    h2 { font-size: 1.35rem; color: #1f4e79; margin-top: 2.2rem; }
    h3 { font-size: 1.08rem; margin-top: 1.5rem; }
    .subtitle { color: #5b6b7c; margin-top: -.6rem; }
    table { border-collapse: collapse; width: 100%; margin: .8rem 0 1.2rem; font-size: .92rem; }
    th, td { border: 1px solid #d5dde5; padding: .45rem .55rem; text-align: left; vertical-align: top; }
    th { background: #eef3f8; }
    img { max-width: 100%; height: auto; border: 1px solid #e1e7ee; }
    figure { margin: 1rem 0 1.4rem; }
    figcaption { color: #5b6b7c; font-size: .88rem; margin-top: .3rem; }
    code { background: #f2f5f8; padding: .1rem .3rem; border-radius: 3px; }
    pre { background: #f5f7fa; padding: .8rem; overflow-x: auto; border-radius: 4px; }
    ul { padding-left: 1.3rem; }
    .note { background: #f6f9fc; border-left: 4px solid #2e75b6; padding: .7rem .9rem; }
    """
    parts = [
        "<!doctype html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        f"<style>{style}</style>",
        "</head>",
        "<body>",
        f"<h1>{html.escape(title)}</h1>",
    ]
    if subtitle:
        parts.append(f'<p class="subtitle">{html.escape(subtitle)}</p>')
    for kind, payload in blocks:
        if kind == "h2":
            parts.append(f"<h2>{html.escape(str(payload))}</h2>")
        elif kind == "h3":
            parts.append(f"<h3>{html.escape(str(payload))}</h3>")
        elif kind == "p":
            parts.append(f"<p>{html.escape(str(payload))}</p>")
        elif kind == "bullets":
            parts.append("<ul>")
            parts.extend(f"<li>{html.escape(str(item))}</li>" for item in payload)
            parts.append("</ul>")
        elif kind == "table":
            parts.append("<table><thead><tr>")
            parts.extend(f"<th>{html.escape(str(value))}</th>" for value in payload["headers"])
            parts.append("</tr></thead><tbody>")
            for row in payload["rows"]:
                parts.append("<tr>")
                parts.extend(f"<td>{html.escape(str(value))}</td>" for value in row)
                parts.append("</tr>")
            parts.append("</tbody></table>")
        elif kind == "image":
            parts.append("<figure>")
            parts.append(
                f'<img src="{html.escape(str(payload["path"]))}" alt="{html.escape(str(payload["caption"]))}">'
            )
            parts.append(f"<figcaption>{html.escape(str(payload['caption']))}</figcaption>")
            parts.append("</figure>")
        elif kind == "code":
            parts.append(f"<pre><code>{html.escape(str(payload['text']))}</code></pre>")
        else:
            raise ValueError(f"unknown report block: {kind}")
    parts.extend(
        [
            "<hr>",
            f'<p class="subtitle">Generated by evaltk on {html.escape(utc_timestamp())}. '
            "Every number comes from the prediction file named above.</p>",
            "</body>",
            "</html>",
        ]
    )
    return "\n".join(parts) + "\n"


def _rows(count: int) -> str:
    """Return '1 row' or '2 rows'."""
    return f"{count} row" if count == 1 else f"{count} rows"


def _p_value(value: float) -> str:
    """Format a p-value without printing a misleading zero."""
    return "p < 0.0001" if value < 0.0001 else f"p={value:.4f}"


def _format_optional(value: Any, digits: int = 2) -> str:
    """Format a metadata value or say that it was not recorded."""
    if value is None:
        return "not recorded"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def build_report(
    pred_path: str | Path,
    out_dir: str | Path,
    *,
    model_name: str | None = None,
    classes: list[str] | None = None,
    force: bool = False,
    compare_path: str | Path | None = None,
    compare_name: str = "comparison model",
    n_boot: int = 2000,
    seed: int = 42,
    calibration_bins: int = 10,
    gallery_size: int = 12,
    goal: str | None = None,
) -> ReportResult:
    """Build the full evaluation report.

    Args:
        pred_path: Prediction archive for the model under test.
        out_dir: Report folder.
        model_name: Name shown in the report. Defaults to metadata or file stem.
        classes: Optional class order; probabilities are reordered when needed.
        force: Allow a repeated test-set evaluation.
        compare_path: Optional second prediction archive on the same test set.
        compare_name: Name of the second model.
        n_boot: Bootstrap resamples for intervals.
        seed: Bootstrap and plotting seed.
        calibration_bins: Number of confidence buckets.
        gallery_size: Number of confident mistakes in the image gallery.
        goal: Optional sentence describing the business goal.

    Returns:
        A :class:`ReportResult` with report paths, figures and metrics.

    Raises:
        FileNotFoundError: If a prediction file is missing.
        ValueError: If prediction files are inconsistent.
        TestSetAlreadyUsedError: If the test set was already evaluated and
            ``force`` is false.
    """
    started = time.perf_counter()
    predictions = _align_classes(load_predictions(pred_path), classes)
    if compare_path is not None:
        comparison_predictions = _align_classes(load_predictions(compare_path), predictions.classes)
        if not np.array_equal(predictions.y_true, comparison_predictions.y_true):
            raise ValueError("the two prediction files must have identical y_true rows")
    else:
        comparison_predictions = None

    resolved_name = model_name or str(predictions.meta.get("model", Path(pred_path).stem))
    output = Path(out_dir)
    figures_dir = output / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    fingerprint = sha256_file(pred_path)
    guard = TestSetGuard(output / "test_set_guard.json").check(
        fingerprint, resolved_name, force=force
    )

    summary = metric_summary(predictions.y_true, predictions.y_pred, predictions.classes)
    confusion_raw = confusion_counts(predictions.y_true, predictions.y_pred, predictions.classes)
    confusion_normalized = confusion_counts(
        predictions.y_true, predictions.y_pred, predictions.classes, normalize="true"
    )
    pairs = most_confused_pairs(predictions.y_true, predictions.y_pred, predictions.classes, top=3)
    baseline = majority_baseline(predictions.y_true, predictions.y_pred, predictions.classes)
    accuracy = accuracy_ci(predictions, n_boot=n_boot, seed=seed)
    macro = macro_f1_ci(predictions, n_boot=n_boot, seed=seed)
    calibration = calibration_summary(predictions, n_bins=calibration_bins)

    ranking: dict[str, Any] | None
    try:
        ranking = ranking_metrics(predictions.y_true, predictions.probs, predictions.classes)
    except ValueError as exc:
        logger.warning("Ranking metrics unavailable: %s", exc)
        ranking = None

    if len(predictions.classes) == 2:
        positive = predictions.classes[1]
        binary_truth = (predictions.y_true == positive).astype(int)
        threshold_table = threshold_sweep(binary_truth, predictions.probs[:, 1])
        save_table_csv(threshold_table, output / "threshold_sweep.csv")
    else:
        threshold_table = None
    confidence_table = confidence_sweep(predictions.confidence(), predictions.correct())
    save_table_csv(confidence_table, output / "confidence_sweep.csv")
    save_table_csv(summary["per_class"], output / "per_class_metrics.csv")
    save_table_csv(calibration["bins"], output / "calibration_bins.csv")

    tag_path = write_error_tags(predictions, output / "error_tags.csv")
    tags = pd.read_csv(tag_path)
    tag_summary = summarise_tags(tags)
    save_table_csv(tag_summary, output / "error_tag_summary.csv")
    mistakes = confident_mistakes(predictions)
    patterns = error_patterns(predictions, tag_summary)

    entries = [{"name": resolved_name, "predictions": predictions}]
    if comparison_predictions is not None:
        entries.append({"name": compare_name, "predictions": comparison_predictions})
    entries.append({"name": "Majority baseline", "predictions": _majority_predictions(predictions)})
    comparison = comparison_table(entries, n_boot=min(n_boot, 2000), seed=seed)
    save_table_csv(comparison, output / "model_comparison.csv")

    paired_accuracy = None
    paired_macro = None
    mcnemar = None
    if comparison_predictions is not None:
        paired_accuracy = paired_bootstrap(
            predictions, comparison_predictions, metric="accuracy", n_boot=n_boot, seed=seed
        )
        paired_macro = paired_bootstrap(
            predictions, comparison_predictions, metric="macro_f1", n_boot=n_boot, seed=seed
        )
        mcnemar = mcnemar_test(predictions, comparison_predictions)

    figures: list[Path] = []
    figures.append(
        plot_confusion(
            confusion_raw,
            predictions.classes,
            figures_dir / "confusion_raw.png",
            title="Confusion matrix (counts)",
        )
    )
    figures.append(
        plot_confusion(
            confusion_normalized,
            predictions.classes,
            figures_dir / "confusion_normalized.png",
            title="Confusion matrix (row shares)",
            normalized=True,
        )
    )
    figures.append(plot_class_metrics(summary["per_class"], figures_dir / "class_metrics.png"))
    if ranking is not None:
        figures.append(
            plot_roc_curve(
                predictions.y_true,
                predictions.probs,
                predictions.classes,
                figures_dir / "roc_curve.png",
            )
        )
        figures.append(
            plot_pr_curve(
                predictions.y_true,
                predictions.probs,
                predictions.classes,
                figures_dir / "pr_curve.png",
            )
        )
    if threshold_table is not None:
        figures.append(plot_threshold_sweep(threshold_table, figures_dir / "threshold_sweep.png"))
    figures.append(plot_confidence_sweep(confidence_table, figures_dir / "confidence_sweep.png"))
    figures.append(
        plot_reliability(calibration["bins"], calibration["ece"], figures_dir / "reliability.png")
    )
    figures.append(
        plot_error_gallery(mistakes.head(gallery_size), figures_dir / "error_gallery.png")
    )
    figures.append(plot_tag_summary(tag_summary, figures_dir / "error_tags.png"))
    figures.append(plot_model_comparison(comparison, figures_dir / "model_comparison.png"))

    blocks: list[Block] = []
    block = blocks.append
    block(("h2", "1. Goal and data"))
    goal_text = goal or (
        f"Judge how well {resolved_name} separates the classes on a held-out test set, "
        "and document the mistakes, the uncertainty and the cost of using it."
    )
    block(("p", goal_text))
    class_counts = pd.Series(predictions.y_true).value_counts()
    source = predictions.meta.get("source", "held-out test split")
    block(
        (
            "bullets",
            [
                f"Predictions: {len(predictions)} test images from {source}.",
                f"Classes: {', '.join(predictions.classes)}.",
                "True rows per class: "
                + ", ".join(
                    f"{name} {int(class_counts.get(name, 0))}" for name in predictions.classes
                )
                + ".",
                f"Model: {resolved_name}. Parameters: "
                f"{_format_optional(predictions.meta.get('parameters'))}."
                if predictions.meta.get("parameters") is not None
                else f"Model: {resolved_name}.",
                f"Test-set evaluations recorded in this folder: {guard['count']}."
                + (" This run was forced." if guard["forced"] else ""),
            ],
        )
    )
    block(
        (
            "p",
            "The test set is used for the final numbers only. Tuning on these rows would "
            "make the scores optimistic; the guard file in this folder records every use.",
        )
    )

    block(("h2", "2. Metrics with intervals"))
    block(
        (
            "p",
            "Accuracy is the share of all rows that are correct. Macro F1 gives every class "
            "equal weight, so a small class cannot hide behind a large one. Brackets show "
            "95 percent bootstrap intervals: resample the test rows many times and keep the "
            "middle 95 percent of the results.",
        )
    )
    metric_rows = [
        [
            "Accuracy",
            f"{summary['accuracy']:.3f}",
            f"[{accuracy['lo']:.3f}, {accuracy['hi']:.3f}]",
            f"{accuracy['n_boot']} resamples",
        ],
        [
            "Macro F1",
            f"{summary['macro']['f1']:.3f}",
            f"[{macro['lo']:.3f}, {macro['hi']:.3f}]",
            f"{macro['n_boot']} resamples",
        ],
        [
            "Weighted F1",
            f"{summary['weighted']['f1']:.3f}",
            "point estimate",
            "weights by class size",
        ],
        [
            "Majority baseline accuracy",
            f"{baseline['accuracy']:.3f}",
            "point estimate",
            f"always predicts {baseline['class']}",
        ],
    ]
    if ranking is not None:
        metric_rows.append(
            [
                "ROC-AUC (macro)",
                f"{ranking['roc_auc']:.3f}",
                "point estimate",
                "ranking quality, threshold free",
            ]
        )
        metric_rows.append(
            [
                "Average precision (macro)",
                f"{ranking['average_precision']:.3f}",
                "point estimate",
                "area under the PR curve",
            ]
        )
    block(
        (
            "table",
            {
                "headers": ["Metric", "Value", "95% interval", "Note"],
                "rows": metric_rows,
            },
        )
    )
    per_class_rows = [
        [
            row["class"],
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            f"{row['f1']:.3f}",
            int(row["support"]),
        ]
        for _, row in summary["per_class"].iterrows()
    ]
    block(
        (
            "table",
            {
                "headers": ["Class", "Precision", "Recall", "F1", "Support"],
                "rows": per_class_rows,
            },
        )
    )
    weakest = summary["per_class"].sort_values("recall").iloc[0]
    block(
        (
            "p",
            f"The weakest recall is {weakest['recall']:.3f} for {weakest['class']}: "
            f"the model finds {weakest['recall']:.1%} of the real {weakest['class']} rows. "
            "Read precision next to it; raising recall by lowering the threshold usually "
            "costs precision.",
        )
    )
    if threshold_table is not None:
        block(
            (
                "p",
                "Binary threshold sweep: each row moves the cut-off on the positive class "
                f"({positive}). The 0.5 row is the default decision shown above.",
            )
        )
        sweep_rows = [
            [
                f"{row['threshold']:.2f}",
                int(row["tp"]),
                int(row["fp"]),
                int(row["fn"]),
                int(row["tn"]),
                f"{row['precision']:.3f}",
                f"{row['recall']:.3f}",
                f"{row['f1']:.3f}",
            ]
            for _, row in threshold_table.iloc[::2].iterrows()
        ]
        block(
            (
                "table",
                {
                    "headers": [
                        "Threshold",
                        "TP",
                        "FP",
                        "FN",
                        "TN",
                        "Precision",
                        "Recall",
                        "F1",
                    ],
                    "rows": sweep_rows,
                },
            )
        )
    else:
        block(
            (
                "p",
                "With more than two classes there is no single positive class, so the "
                "confidence sweep below rejects low-confidence rows instead of moving a "
                "binary cut-off.",
            )
        )
    block(
        (
            "p",
            f"Calibration: ECE {calibration['ece']:.3f}, maximum gap "
            f"{calibration['mce']:.3f}, Brier score {calibration['brier']:.3f}. "
            "ECE near zero means a stated 0.90 confidence is right about 90 percent of the time.",
        )
    )
    block(
        (
            "image",
            {
                "path": "figures/class_metrics.png",
                "caption": "Per-class precision, recall and F1. Compare the shortest bar.",
            },
        )
    )
    if ranking is not None:
        block(
            (
                "image",
                {
                    "path": "figures/roc_curve.png",
                    "caption": "ROC curve. The dashed diagonal is random guessing.",
                },
            )
        )
        block(
            (
                "image",
                {
                    "path": "figures/pr_curve.png",
                    "caption": "Precision-recall curve. The low-recall end is where a cautious model lives.",
                },
            )
        )
    if threshold_table is not None:
        block(
            (
                "image",
                {
                    "path": "figures/threshold_sweep.png",
                    "caption": "Precision, recall and F1 against the decision threshold.",
                },
            )
        )
    block(
        (
            "image",
            {
                "path": "figures/confidence_sweep.png",
                "caption": "Confidence sweep: rejecting uncertain rows raises accuracy but lowers coverage.",
            },
        )
    )
    block(
        (
            "image",
            {
                "path": "figures/reliability.png",
                "caption": "Reliability diagram. Bars close to the diagonal are calibrated.",
            },
        )
    )

    block(("h2", "3. Confusion matrices"))
    block(
        (
            "p",
            "Rows are actual classes and columns are predicted classes. The diagonal holds "
            "correct answers; every off-diagonal cell is a specific mistake.",
        )
    )
    block(
        (
            "image",
            {
                "path": "figures/confusion_raw.png",
                "caption": "Raw confusion matrix: how many images landed in each cell.",
            },
        )
    )
    block(
        (
            "image",
            {
                "path": "figures/confusion_normalized.png",
                "caption": "Row-normalised confusion matrix: of the real rows in a class, where did they go?",
            },
        )
    )
    if pairs:
        pair_rows = [
            [
                item["actual"],
                item["predicted"],
                item["count"],
                f"{item['share_of_actual']:.1%}",
            ]
            for item in pairs
        ]
        block(
            (
                "table",
                {
                    "headers": [
                        "Actual class",
                        "Predicted as",
                        "Images",
                        "Share of actual class",
                    ],
                    "rows": pair_rows,
                },
            )
        )
        top_pair = pairs[0]
        block(
            (
                "p",
                f"The most confused pair is {top_pair['actual']} predicted as "
                f"{top_pair['predicted']} ({top_pair['count']} images, "
                f"{top_pair['share_of_actual']:.1%} of that class). Check whether the "
                "classes are visually close or the labels are noisy before changing the model.",
            )
        )
    else:
        block(("p", "There are no off-diagonal mistakes to rank."))

    block(("h2", "4. Error analysis"))
    block(
        (
            "p",
            "The gallery shows the model's most confident mistakes first. A wrong answer "
            "with confidence 0.95 is more informative than a wrong answer at 0.40: it often "
            "signals a label error or a shortcut the model learned.",
        )
    )
    block(
        (
            "image",
            {
                "path": "figures/error_gallery.png",
                "caption": "Most confident mistakes. Synthetic runs draw placeholders when the image files are absent.",
            },
        )
    )
    if not mistakes.empty:
        ordered = mistakes.head(5)
        tag_by_rank = tags.set_index("rank")
        mistake_rows = []
        for _, row in ordered.iterrows():
            rank = int(row["rank"])
            suggested = (
                str(tag_by_rank.loc[rank, "suggested_tag"])
                if rank in tag_by_rank.index
                else "other"
            )
            mistake_rows.append(
                [
                    rank,
                    row["file"],
                    row["true"],
                    row["predicted"],
                    f"{row['confidence']:.3f}",
                    suggested,
                ]
            )
        block(
            (
                "table",
                {
                    "headers": [
                        "Rank",
                        "File",
                        "True",
                        "Predicted",
                        "Confidence",
                        "Suggested tag",
                    ],
                    "rows": mistake_rows,
                },
            )
        )
    tag_rows = [
        [row["tag"], int(row["count"]), f"{row['share']:.1%}"] for _, row in tag_summary.iterrows()
    ]
    block(
        (
            "table",
            {
                "headers": ["Tag", "Mistakes", "Share of reviewed mistakes"],
                "rows": tag_rows,
            },
        )
    )
    block(
        (
            "image",
            {
                "path": "figures/error_tags.png",
                "caption": "Counts by tag. Edit error_tags.csv with a human review and rerun with --force.",
            },
        )
    )
    for number, pattern in enumerate(patterns, start=1):
        block(("h3", f"Pattern {number}"))
        block(("p", f"Observation: {pattern['observation']}"))
        block(("p", f"Recommended action: {pattern['action']}"))

    block(("h2", "5. Model comparison"))
    block(
        (
            "p",
            "All rows use the same test set and the same true labels. Accuracy is shown with "
            "its 95 percent interval; parameters, latency and model size are the cost side of "
            "the choice.",
        )
    )
    comparison_rows = []
    for _, row in comparison.iterrows():
        comparison_rows.append(
            [
                row["model"],
                f"{row['accuracy']:.3f} [{row['accuracy_lo']:.3f}, {row['accuracy_hi']:.3f}]",
                f"{row['macro_f1']:.3f} [{row['macro_f1_lo']:.3f}, {row['macro_f1_hi']:.3f}]",
            ]
        )
    block(
        (
            "table",
            {
                "headers": ["Model", "Accuracy (95% interval)", "Macro F1 (95% interval)"],
                "rows": comparison_rows,
            },
        )
    )
    cost_rows = [
        [
            row["model"],
            _format_optional(row["parameters"]),
            _format_optional(row["ms_per_image"]),
            _format_optional(row["size_mb"]),
        ]
        for _, row in comparison.iterrows()
    ]
    block(
        (
            "table",
            {
                "headers": ["Model", "Parameters", "Milliseconds per image", "Model size (MB)"],
                "rows": cost_rows,
            },
        )
    )
    if paired_accuracy is not None and paired_macro is not None and mcnemar is not None:
        block(
            (
                "p",
                f"Paired bootstrap on accuracy: {resolved_name} "
                f"{paired_accuracy['score_a']:.3f} versus {compare_name} "
                f"{paired_accuracy['score_b']:.3f}; difference "
                f"{paired_accuracy['difference']:+.3f} "
                f"(95% CI {paired_accuracy['lo']:+.3f} to {paired_accuracy['hi']:+.3f}, "
                f"bootstrap {_p_value(paired_accuracy['p_value'])}). "
                f"{paired_accuracy['conclusion']}",
            )
        )
        block(
            (
                "p",
                f"Paired bootstrap on macro F1: difference "
                f"{paired_macro['difference']:+.3f} "
                f"(95% CI {paired_macro['lo']:+.3f} to {paired_macro['hi']:+.3f}, "
                f"{_p_value(paired_macro['p_value'])}). {paired_macro['conclusion']}",
            )
        )
        block(
            (
                "p",
                f"McNemar test ({mcnemar['method']}): {_rows(mcnemar['b'])} only the first model "
                f"got right, {_rows(mcnemar['c'])} only {compare_name} got right, "
                f"{_p_value(mcnemar['p_value'])}. A small p-value says the direction of the "
                "difference is unlikely to be luck, not that the gap is large.",
            )
        )
    else:
        block(
            (
                "p",
                "Only one model was supplied, so the comparison focuses on the majority "
                "baseline. Supply a second prediction file with --compare to add a paired "
                "bootstrap and McNemar test.",
            )
        )
    block(
        (
            "image",
            {
                "path": "figures/model_comparison.png",
                "caption": "Accuracy with 95 percent intervals. Overlapping intervals are not a winner.",
            },
        )
    )

    block(("h2", "6. Limitations"))
    interval_width = accuracy["hi"] - accuracy["lo"]
    smallest_support = int(summary["per_class"]["support"].min())
    limitation_bullets = [
        f"The test set has {len(predictions)} images. The accuracy interval spans "
        f"{interval_width:.3f}; a difference smaller than that is not evidence of a better model.",
        f"The smallest class has {smallest_support} test images, so its per-class scores are "
        "the least certain.",
        f"Calibration ECE is {calibration['ece']:.3f}. "
        + (
            "Probabilities should not be read as guaranteed chances; recalibrate before using "
            "them as risk scores."
            if calibration["ece"] > 0.10
            else "Probabilities are reasonably close to observed frequencies on this test set."
        ),
        "The model was measured on one split of one dataset. New cameras, lighting or "
        "locations can change the input distribution and the scores.",
        "Error tags in error_tags.csv are first suggestions from confidence and confusion "
        "rules; a human review is still required.",
        "The final test set must not be used to choose hyperparameters. The guard file "
        "records every evaluation so this rule is visible.",
    ]
    if comparison_predictions is not None:
        limitation_bullets.append(
            f"The comparison with {compare_name} is valid only because both models share the "
            "same test rows; it is not evidence about training cost or deployment risk."
        )
    block(("bullets", limitation_bullets))

    block(("h2", "7. Reproducibility"))
    block(
        (
            "p",
            "Regenerate this report from the module folder. The prediction file is the only "
            "input; every table and figure is derived from it.",
        )
    )
    command = (
        f"python -m evaltk.cli report --pred {Path(pred_path).as_posix()} "
        f'--out {output.as_posix()} --model-name "{resolved_name}" --seed {seed} '
        f"--n-boot {n_boot}"
    )
    if compare_path is not None:
        command += f" --compare {Path(compare_path).as_posix()} --force"
    block(("code", {"language": "bash", "text": command}))
    block(
        (
            "p",
            "Files written next to this report: per_class_metrics.csv, confidence_sweep.csv, "
            "calibration_bins.csv, error_tags.csv, error_tag_summary.csv, model_comparison.csv, "
            "run_summary.json and test_set_guard.json.",
        )
    )

    title = f"Evaluation report: {resolved_name}"
    subtitle = f"Generated {utc_timestamp()} with seed {seed}"
    markdown = render_markdown(title, blocks)
    report_md = output / "evaluation_report.md"
    report_md.write_text(markdown, encoding="utf-8")
    report_html = output / "evaluation_report.html"
    report_html.write_text(render_html(title, blocks, subtitle), encoding="utf-8")

    seconds = round(time.perf_counter() - started, 3)
    write_run_summary(
        output,
        device="cpu",
        seconds=seconds,
        metrics={
            "accuracy": summary["accuracy"],
            "accuracy_lo": accuracy["lo"],
            "accuracy_hi": accuracy["hi"],
            "macro_f1": summary["macro"]["f1"],
            "macro_f1_lo": macro["lo"],
            "macro_f1_hi": macro["hi"],
            "ece": calibration["ece"],
            "roc_auc": ranking["roc_auc"] if ranking else None,
        },
        config={
            "predictions": str(pred_path),
            "classes": predictions.classes,
            "n_boot": n_boot,
            "seed": seed,
            "calibration_bins": calibration_bins,
        },
        extra={
            "model": resolved_name,
            "comparison": str(compare_path) if compare_path is not None else None,
            "test_set_guard": {
                "count": guard["count"],
                "forced": guard["forced"],
                "fingerprint": fingerprint,
                "history": guard["history"],
            },
            "tag_sheet": str(tag_path),
            "report_markdown": str(report_md),
            "report_html": str(report_html),
        },
    )
    logger.info("Wrote evaluation report to %s", report_md)
    return ReportResult(
        out_dir=output,
        report_md=report_md,
        report_html=report_html,
        figures=figures,
        metrics=summary,
        comparison=comparison,
        guard=guard,
    )
