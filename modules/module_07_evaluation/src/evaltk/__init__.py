"""Evaluation toolkit for image classifiers (Module 7).

The package reads a ``predictions.npz`` file and produces metrics, figures and
a complete evaluation report. It never trains a model unless you explicitly run
``evaltk.train_baseline``.

Typical use::

    from evaltk import load_predictions, build_report

    predictions = load_predictions("outputs/resnet18/predictions.npz")
    result = build_report("outputs/resnet18/predictions.npz", "reports")
"""

from evaltk.calibration import (
    brier_score,
    calibration_summary,
    expected_calibration_error,
    reliability_bins,
)
from evaltk.compare import (
    accuracy_ci,
    bootstrap_ci,
    comparison_table,
    macro_f1_ci,
    mcnemar_test,
    paired_bootstrap,
)
from evaltk.errors import confident_mistakes, summarise_tags, write_error_tags
from evaltk.metrics import (
    binary_counts,
    confidence_sweep,
    confusion_counts,
    majority_baseline,
    metric_summary,
    metrics_from_counts,
    most_confused_pairs,
    per_class_metrics,
    ranking_metrics,
    threshold_sweep,
)
from evaltk.predictions import (
    PredictionSet,
    degrade_predictions,
    load_predictions,
    make_synthetic_predictions,
    save_predictions,
)
from evaltk.report import ReportResult, TestSetAlreadyUsedError, TestSetGuard, build_report

__all__ = [
    "PredictionSet",
    "ReportResult",
    "TestSetAlreadyUsedError",
    "TestSetGuard",
    "accuracy_ci",
    "binary_counts",
    "bootstrap_ci",
    "brier_score",
    "build_report",
    "calibration_summary",
    "comparison_table",
    "confidence_sweep",
    "confident_mistakes",
    "confusion_counts",
    "degrade_predictions",
    "expected_calibration_error",
    "load_predictions",
    "macro_f1_ci",
    "majority_baseline",
    "make_synthetic_predictions",
    "mcnemar_test",
    "metric_summary",
    "metrics_from_counts",
    "most_confused_pairs",
    "paired_bootstrap",
    "per_class_metrics",
    "ranking_metrics",
    "reliability_bins",
    "save_predictions",
    "summarise_tags",
    "threshold_sweep",
    "write_error_tags",
]

__version__ = "1.0.0"
