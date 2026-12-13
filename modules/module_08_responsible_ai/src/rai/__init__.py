"""Responsible AI toolkit (`rai`).

The package accompanies handbook Module 8. It contains small, importable
helpers for the three lessons:

* :mod:`rai.regularisation` - underfit/good/overfit curves and remedies.
* :mod:`rai.leakage` - duplicate, group and filename leakage checks.
* :mod:`rai.imbalance` - class weights, samplers and imbalance experiments.
* :mod:`rai.slices` - per-group metrics with confidence intervals.
* :mod:`rai.model_card` - model cards, review thresholds and checklists.
* :mod:`rai.privacy` - EXIF/GPS removal and before/after reports.
"""

from __future__ import annotations

from rai.imbalance import (
    class_weights_from_counts,
    make_imbalanced_imagefolder,
    make_weighted_sampler,
    oversample_indices,
)
from rai.leakage import (
    find_duplicate_hashes,
    find_filename_label_leakage,
    find_near_duplicates,
    find_shared_groups,
    leakage_audit,
)
from rai.model_card import (
    REQUIRED_SECTIONS,
    render_model_card,
    simulate_review_policy,
    validate_model_card,
    write_model_card,
)
from rai.privacy import metadata_report, strip_directory, strip_exif
from rai.slices import compute_slice_metrics, plot_slice_accuracy, simulate_metadata

__all__ = [
    "REQUIRED_SECTIONS",
    "class_weights_from_counts",
    "compute_slice_metrics",
    "find_duplicate_hashes",
    "find_filename_label_leakage",
    "find_near_duplicates",
    "find_shared_groups",
    "leakage_audit",
    "make_imbalanced_imagefolder",
    "make_weighted_sampler",
    "metadata_report",
    "oversample_indices",
    "plot_slice_accuracy",
    "render_model_card",
    "simulate_metadata",
    "simulate_review_policy",
    "strip_directory",
    "strip_exif",
    "validate_model_card",
    "write_model_card",
]

__version__ = "1.0.0"
