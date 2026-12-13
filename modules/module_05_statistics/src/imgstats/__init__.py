"""Statistics helpers for image datasets (Module 5).

The package is deliberately independent of PyTorch. Every function works on
plain NumPy arrays, pandas tables and PIL images so the labs run quickly on a
CPU laptop.

Typical use::

    from imgstats import extract_features, build_report

    frame = extract_features("data/pets_mini")
    result = build_report("data/pets_mini", "reports")
"""

from imgstats.describe import (
    class_balance,
    class_summary,
    describe_frame,
    rule_based_findings,
    zscore_outliers,
)
from imgstats.distributions import (
    clt_experiment,
    empirical_rule,
    flag_outliers,
    simulate_binomial,
    simulate_exponential,
    simulate_normal,
    softmax,
    standard_error,
    zscore,
)
from imgstats.features import (
    FEATURE_COLUMNS,
    extract_features,
    image_features,
    mean_image_per_class,
)
from imgstats.inference import (
    bootstrap_ci,
    cohens_d,
    compare_models,
    correlation_matrix,
    mannwhitney,
    multiple_testing_demo,
    welch_ttest,
)
from imgstats.report import ReportResult, build_report

__all__ = [
    "FEATURE_COLUMNS",
    "ReportResult",
    "bootstrap_ci",
    "build_report",
    "class_balance",
    "class_summary",
    "clt_experiment",
    "cohens_d",
    "compare_models",
    "correlation_matrix",
    "describe_frame",
    "empirical_rule",
    "extract_features",
    "flag_outliers",
    "image_features",
    "mannwhitney",
    "mean_image_per_class",
    "multiple_testing_demo",
    "rule_based_findings",
    "simulate_binomial",
    "simulate_exponential",
    "simulate_normal",
    "softmax",
    "standard_error",
    "welch_ttest",
    "zscore",
    "zscore_outliers",
]

__version__ = "1.0.0"
