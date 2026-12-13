"""STUDENT TEMPLATE — evaluate once and write the reports.

Your job:
1. Load ``models/best.pt`` and ``models/model_meta.json``.
2. Predict every image in the test split with the same preprocessing as training.
3. Save ``reports/predictions.csv`` and ``reports/metrics.json``.
4. Report accuracy and macro F1 with 95% bootstrap intervals, per-class
   precision/recall/F1, and a confusion matrix.
5. Generate ``reports/evaluation_report.md`` and ``reports/model_card.md`` from
   the saved predictions, so the numbers can be rebuilt without the model.

Hints:
- Reuse ``utils.bootstrap_ci`` and ``utils.classification_metrics``.
- Use 1000 resamples with a fixed seed.
- ``python -m src.evaluate --report-only`` must work from ``predictions.csv``
  alone. That is how you prove the report was not typed by hand.
- Include at least three specific limitations with sample sizes or measured
  drops. "May not work in all cases" is not acceptable.

The reference solution is in ``../reference_project/src/evaluate.py``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.utils import apply_smoke_overrides, load_config

LOGGER = logging.getLogger(__name__)


def load_model(
    meta_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from metadata and load its weights.

    TODO: read the class list, build the same architecture and load the state
    dictionary with ``weights_only=True``.
    """
    raise NotImplementedError("TODO: implement load_model in src/evaluate.py")


def predict_split(
    model: nn.Module,
    config: dict[str, Any],
    split: str = "test",
    device: torch.device | None = None,
    expected_classes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Predict every image in one split and return one row per image.

    Each row needs ``image``, ``true_label``, ``pred_label``, ``confidence`` and
    one ``prob_<class>`` column per class.

    TODO: check that the dataset class order matches the checkpoint class order.
    """
    raise NotImplementedError("TODO: implement predict_split in src/evaluate.py")


def save_predictions(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write prediction rows to CSV."""
    raise NotImplementedError("TODO: implement save_predictions in src/evaluate.py")


def load_predictions(path: str | Path) -> list[dict[str, Any]]:
    """Read a prediction CSV written by :func:`save_predictions`."""
    raise NotImplementedError("TODO: implement load_predictions in src/evaluate.py")


def metrics_from_rows(
    rows: list[dict[str, Any]],
    class_names: list[str],
    meta: dict[str, Any] | None = None,
    dataset_label: str | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute point metrics, bootstrap intervals and per-class scores.

    TODO: return a JSON-serialisable dictionary with ``accuracy``,
    ``accuracy_ci95``, ``macro_f1``, ``macro_f1_ci95``, ``per_class``,
    ``confusion_matrix`` and ``n_test``.
    """
    raise NotImplementedError("TODO: implement metrics_from_rows in src/evaluate.py")


def render_evaluation_report(
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    path: str | Path,
) -> Path:
    """Write the evaluation report in Markdown.

    TODO: include summary, data, per-class table, confusion matrix, error
    analysis, model comparison, reproduction commands and caveats.
    """
    raise NotImplementedError("TODO: implement render_evaluation_report in src/evaluate.py")


def render_model_card(
    metrics: dict[str, Any],
    config: dict[str, Any],
    path: str | Path,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Write a responsible-AI model card.

    TODO: include intended use, out-of-scope use, data, performance, limitations,
    ethical considerations, human oversight and maintenance.
    """
    raise NotImplementedError("TODO: implement render_model_card in src/evaluate.py")


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for ``python -m src.evaluate``."""
    parser = argparse.ArgumentParser(description="Evaluate your model and build reports.")
    parser.add_argument("--config", default="configs/smoke.yaml", help="YAML configuration file.")
    parser.add_argument("--smoke", action="store_true", help="Use the synthetic smoke settings.")
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild reports from reports/predictions.csv without the model.",
    )
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", default=None, help="Override device: cpu, cuda or mps.")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Evaluate the model or regenerate the documentation.

    TODO: when ``--report-only`` is set, read predictions.csv and rebuild the
    metrics, figures, report and model card. Otherwise run the test split once.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    if args.report_only:
        raise NotImplementedError("TODO: rebuild reports from reports/predictions.csv")
    raise NotImplementedError("TODO: evaluate the test split in src/evaluate.py")


if __name__ == "__main__":
    main()
