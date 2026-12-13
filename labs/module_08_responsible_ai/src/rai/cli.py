"""Command line entry point for the responsible-AI toolkit.

Usage::

    python -m rai.cli smoke
    python -m rai.cli audit --run outputs/imbalance_demo --meta data/meta.csv --out reports
    python -m rai.cli card --config configs/model_card.yaml --out reports/MODEL_CARD.md
    python -m rai.cli leak-check --data data/leaky_demo --out reports/leakage.md
    python -m rai.cli checklist --config configs/checklist.yaml --out reports/checklist.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rai.imbalance import class_balance_ratio
from rai.leakage import (
    create_leaky_demo,
    leakage_audit,
    write_leakage_report,
)
from rai.model_card import (
    checklist_markdown,
    render_model_card,
    simulate_review_policy,
    validate_model_card,
    write_model_card,
)
from rai.slices import compute_slice_metrics, merge_predictions_with_metadata, render_slice_table

logger = logging.getLogger(__name__)

MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CARD = MODULE_ROOT / "configs" / "model_card.yaml"
DEFAULT_AUDIT = MODULE_ROOT / "configs" / "audit.yaml"
DEFAULT_CHECKLIST = MODULE_ROOT / "configs" / "checklist.yaml"


def _configure_logging(level: str = "INFO") -> None:
    """Configure the course logging format."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(levelname)s %(name)s: %(message)s",
    )


def _optional_float(value: Any) -> float | None:
    """Return a float or ``None`` for missing values."""
    if value is None or pd.isna(value):
        return None
    return float(value)


def _metrics_from_predictions(predictions: pd.DataFrame) -> dict[str, Any]:
    """Compute overall, per-class and confusion-matrix metrics."""
    from sklearn.metrics import confusion_matrix, f1_score, recall_score

    truth = predictions["y_true"].astype(str).to_numpy()
    predicted = predictions["y_pred"].astype(str).to_numpy()
    classes = sorted(set(truth) | set(predicted))
    recalls = recall_score(truth, predicted, labels=classes, average=None, zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=classes)
    counts = pd.Series(truth).value_counts().to_dict()
    return {
        "accuracy": round(float(np.mean(truth == predicted)), 4),
        "macro_f1": round(float(f1_score(truth, predicted, average="macro", zero_division=0)), 4),
        "classes": classes,
        "class_counts": {str(key): int(value) for key, value in counts.items()},
        "per_class_recall": {
            name: round(float(recalls[index]), 4) for index, name in enumerate(classes)
        },
        "confusion_matrix": matrix.tolist(),
        "n": int(len(predictions)),
    }


def run_audit(
    run_dir: str | Path,
    meta_path: str | Path | None,
    out_dir: str | Path,
    data_root: str | Path | None = None,
    card_path: str | Path | None = None,
    gap_threshold: float = 0.10,
) -> dict[str, Any]:
    """Build ``audit_report.md`` and optionally ``MODEL_CARD.md``.

    Args:
        run_dir: Folder with ``predictions.csv`` and optionally
            ``run_summary.json`` and ``model_card.yaml``.
        meta_path: CSV with ``image_id``, ``camera`` and ``lighting`` columns.
        out_dir: Report destination.
        data_root: Optional dataset root for the leakage checks.
        card_path: Optional model-card YAML. When omitted, the function looks
            for ``<run_dir>/model_card.yaml`` then ``configs/model_card.yaml``.
        gap_threshold: Slice gap that triggers a warning.

    Returns:
        Dictionary with the metrics and written paths.
    """
    run = Path(run_dir)
    predictions_path = run / "predictions.csv"
    if not predictions_path.exists():
        raise FileNotFoundError(
            f"{predictions_path} not found. Run lab 8.2 first: "
            "python labs/lab_8_2_imbalance_bias/imbalance_experiment.py --smoke"
        )
    predictions = pd.read_csv(predictions_path)
    metrics = _metrics_from_predictions(predictions)

    slices: dict[str, Any] | None = None
    if meta_path is not None:
        merged = merge_predictions_with_metadata(predictions, meta_path)
        if merged.empty:
            logger.warning("Metadata ids did not match any prediction rows; slices were skipped.")
        elif "camera" in merged.columns or "lighting" in merged.columns:
            slices = compute_slice_metrics(
                merged["y_true"],
                merged["y_pred"],
                merged,
                gap_threshold=gap_threshold,
            )

    run_summary: dict[str, Any] = {}
    summary_path = run / "run_summary.json"
    if summary_path.exists():
        run_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    leakage: dict[str, Any] | None = None
    if data_root is not None:
        meta_for_leak = meta_path
        if meta_for_leak is None and (Path(data_root) / "meta.csv").exists():
            meta_for_leak = Path(data_root) / "meta.csv"
        try:
            leakage = leakage_audit(data_root, metadata=meta_for_leak)
        except ValueError as error:
            # The dataset can be audited without a group column; only the
            # group-crossing check needs one.
            logger.warning("Skipping the group check: %s", error)
            leakage = leakage_audit(data_root, metadata=None)

    resolved_card: Path | None = Path(card_path) if card_path else None
    if resolved_card is None:
        for candidate in (run / "model_card.yaml", DEFAULT_CARD):
            if candidate.exists():
                resolved_card = candidate
                break

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    card_markdown: str | None = None
    card_out: Path | None = None
    if resolved_card is not None and resolved_card.exists():
        from labkit import load_yaml

        card_data = load_yaml(resolved_card)
        validate_model_card(card_data)
        card_markdown = render_model_card(
            card_data, generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds")
        )
        card_out = destination / "MODEL_CARD.md"
        card_out.write_text(card_markdown, encoding="utf-8")

    actions: list[str] = []
    if leakage and leakage["findings"]:
        actions.append(f"Fix {leakage['findings']} leakage finding(s) before trusting this score.")
    if slices and any(slices["flagged"].values()):
        weak = ", ".join(
            f"{column} (gap {gap:.2f})"
            for column, gap in slices["gaps"].items()
            if slices["flagged"][column]
        )
        actions.append(f"Investigate weak slices: {weak}. Collect more data or document the limit.")
    minority = min(metrics["per_class_recall"], key=metrics["per_class_recall"].get)
    if metrics["per_class_recall"][minority] < 0.8:
        actions.append(
            f"Recall for the weakest class '{minority}' is "
            f"{metrics['per_class_recall'][minority]:.0%}; try class weights or a balanced sampler."
        )
    if metrics["accuracy"] >= 0.95 and metrics["macro_f1"] < metrics["accuracy"] - 0.1:
        actions.append(
            "High accuracy but much lower macro-F1: the majority class is hiding rare-class errors."
        )
    actions.append("Route predictions below the review confidence to a human and log the decision.")

    lines = [
        "# Responsible AI audit",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}  ",
        f"Run: `{run}`  ",
        f"Predictions: `{predictions_path}`",
        "",
        "## Overall metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Images | {metrics['n']} |",
        f"| Accuracy | {metrics['accuracy']:.2%} |",
        f"| Macro-F1 | {metrics['macro_f1']:.2f} |",
        "",
        "### Per-class recall",
        "",
        "| Class | Recall | Test images |",
        "|---|---:|---:|",
    ]
    for name in metrics["classes"]:
        lines.append(
            f"| {name} | {metrics['per_class_recall'][name]:.2%} | "
            f"{metrics['class_counts'].get(name, 0)} |"
        )

    lines.extend(
        [
            "",
            "## Class balance",
            "",
            f"Smallest / largest class count: **{class_balance_ratio(metrics['class_counts']):.2f}**. "
            "A value near 1.0 is balanced; a small value means accuracy can hide a rare-class failure.",
            "",
            "Confusion matrix (rows = true, columns = predicted):",
            "",
            "| true \\ predicted | " + " | ".join(metrics["classes"]) + " |",
            "|---|" + "---:|" * len(metrics["classes"]),
        ]
    )
    for name, row in zip(metrics["classes"], metrics["confusion_matrix"], strict=False):
        lines.append(f"| {name} | " + " | ".join(str(value) for value in row) + " |")

    lines.extend(["", "## Slice performance", ""])
    if slices is None:
        lines.append(
            "Slices were not computed. Supply `--meta` with `image_id` values "
            "that match the predictions, plus `camera` or `lighting` columns."
        )
    else:
        lines.append(render_slice_table(slices))
        lines.append("")
        for column, flagged in slices["flagged"].items():
            state = "FLAGGED" if flagged else "within threshold"
            lines.append(
                f"- `{column}`: largest gap {slices['gaps'][column]:.2f}, {state} "
                f"(threshold {slices['gap_threshold']:.2f})."
            )

    lines.extend(["", "## Leakage checks", ""])
    if leakage is None:
        lines.append(
            "No dataset root was supplied. Run `python -m rai.cli leak-check --data <root>`."
        )
    elif leakage["findings"] == 0:
        lines.append("No duplicate, group or filename leakage was found.")
    else:
        lines.append(f"**{leakage['findings']} finding(s).**")
        lines.append(
            f"- exact duplicates across splits: {len(leakage['duplicates'])}\n"
            f"- near duplicates across splits: {len(leakage['near_duplicates'])}\n"
            f"- shared groups: {len(leakage['shared_groups'])}\n"
            f"- label names in file names: {len(leakage['filename_leaks'])}"
        )
        lines.append("Run `python -m rai.cli leak-check` for the full table.")

    lines.extend(["", "## Model card", ""])
    if card_out is not None:
        lines.append(f"Generated from `{resolved_card}`: [{card_out.name}]({card_out.name}).")
    else:
        lines.append(
            "No model-card YAML found. Start from `configs/model_card.yaml` and write one."
        )

    lines.extend(["", "## Recommended actions", ""])
    lines.extend(f"{index}. {action}" for index, action in enumerate(actions, start=1))
    lines.extend(
        [
            "",
            "## What this audit does not prove",
            "",
            "These numbers describe the supplied predictions. They do not prove "
            "performance on new cameras, new sites or new people. Use a pilot "
            "with fresh images and keep a human in the loop for high-impact decisions.",
            "",
        ]
    )
    report_path = destination / "audit_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")

    payload = {
        "metrics": metrics,
        "slices": slices,
        "leakage": leakage,
        "run_summary": {
            key: run_summary.get(key)
            for key in ("device", "batch_size", "image_size", "epochs", "seconds", "git_commit")
            if key in run_summary
        },
        "actions": actions,
        "paths": {
            "audit_report": str(report_path),
            "model_card": str(card_out) if card_out is not None else None,
        },
    }
    (destination / "audit_report.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Wrote audit report to %s", report_path)
    return payload


def _smoke_predictions(root: Path) -> tuple[Path, Path, Path]:
    """Write synthetic predictions, metadata and a model card into ``root``."""
    from labkit import save_json

    run_dir = root / "smoke_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    n_majority, n_minority = 120, 24
    y_true = np.array(["normal"] * n_majority + ["defect"] * n_minority)
    # Majority is easy, minority is deliberately weak (the audit should catch it).
    y_pred = np.where(
        y_true == "normal",
        np.where(rng.random(y_true.size) < 0.92, "normal", "defect"),
        np.where(rng.random(y_true.size) < 0.55, "defect", "normal"),
    )
    confidence = np.clip(
        np.where(
            y_true == y_pred,
            rng.uniform(0.62, 0.99, y_true.size),
            rng.uniform(0.35, 0.78, y_true.size),
        ),
        0.01,
        0.999,
    )
    image_ids = [f"img_{index:04d}" for index in range(y_true.size)]
    predictions = pd.DataFrame(
        {
            "image_id": image_ids,
            "y_true": y_true,
            "y_pred": y_pred,
            "confidence": np.round(confidence, 4),
        }
    )
    predictions["correct"] = predictions["y_true"] == predictions["y_pred"]
    predictions_path = run_dir / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    meta = pd.DataFrame(
        {
            "image_id": image_ids,
            "camera": rng.choice(
                ["phone", "dslr", "webcam"], size=y_true.size, p=[0.6, 0.25, 0.15]
            ),
            "lighting": rng.choice(
                ["bright", "dim", "backlit"], size=y_true.size, p=[0.55, 0.3, 0.15]
            ),
        }
    )
    meta_path = run_dir / "meta.csv"
    meta.to_csv(meta_path, index=False)

    from labkit import load_yaml

    card_data = (
        load_yaml(DEFAULT_CARD)
        if DEFAULT_CARD.exists()
        else {
            "model_name": "Smoke test classifier",
            "purpose": "Synthetic smoke test of the audit pipeline.",
            "out_of_scope": ["Real decisions"],
            "data": {"source": "synthetic"},
            "metrics": {"accuracy": "synthetic"},
            "limitations": ["Synthetic only"],
            "human_oversight": "Not needed for a smoke test",
            "maintenance": "None",
            "version": "0.0.0-smoke",
        }
    )
    card_path = run_dir / "model_card.yaml"
    import yaml

    card_path.write_text(yaml.safe_dump(card_data, sort_keys=False), encoding="utf-8")
    save_json(
        run_dir / "run_summary.json",
        {
            "device": "cpu",
            "batch_size": 16,
            "image_size": 48,
            "epochs": 1,
            "seconds": 0.0,
            "metrics": {"accuracy": float(predictions["correct"].mean())},
        },
    )
    return run_dir, meta_path, card_path


def command_smoke(args: argparse.Namespace) -> int:
    """Run a synthetic end-to-end audit and print the outputs."""
    started = time.perf_counter()
    root = Path(args.out) if args.out else MODULE_ROOT / "outputs" / "smoke"
    run_dir, meta_path, _ = _smoke_predictions(root)
    reports = root / "reports"
    payload = run_audit(run_dir, meta_path, reports, gap_threshold=0.10)
    rows = simulate_review_policy(
        pd.read_csv(run_dir / "predictions.csv")["confidence"],
        pd.read_csv(run_dir / "predictions.csv")["correct"],
    )
    (reports / "review_policy.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - started
    print("SMOKE PASS")
    print(f"  run:      {run_dir}")
    print(f"  audit:    {payload['paths']['audit_report']}")
    print(f"  card:     {payload['paths']['model_card']}")
    print(f"  accuracy: {payload['metrics']['accuracy']:.2%}")
    print(f"  seconds:  {elapsed:.2f}")
    return 0


def command_audit(args: argparse.Namespace) -> int:
    """Run the audit and print the report path."""
    payload = run_audit(
        args.run_dir,
        args.meta,
        args.out,
        data_root=args.data,
        card_path=args.card,
        gap_threshold=args.gap_threshold,
    )
    print(f"audit report: {payload['paths']['audit_report']}")
    if payload["paths"]["model_card"]:
        print(f"model card:   {payload['paths']['model_card']}")
    return 0


def command_card(args: argparse.Namespace) -> int:
    """Render a model card from YAML."""
    path = write_model_card(args.config, args.out)
    print(f"model card: {path}")
    return 0


def command_leak_check(args: argparse.Namespace) -> int:
    """Run leakage checks, creating the planted demo when needed."""
    data_root = Path(args.data)
    if not data_root.exists():
        created = create_leaky_demo(data_root)
        print(f"created planted-leak demo: {created['root']}")
    metadata = args.meta
    if metadata is None and (data_root / "meta.csv").exists():
        metadata = data_root / "meta.csv"
    try:
        audit = leakage_audit(
            data_root,
            metadata=metadata,
            group_column=args.group_column,
            split_column=args.split_column,
            max_distance=args.max_distance,
        )
    except ValueError as error:
        print(f"Group check skipped: {error}")
        audit = leakage_audit(data_root, max_distance=args.max_distance)
    path = write_leakage_report(audit, args.out)
    print(f"leakage report: {path}")
    print(f"findings: {audit['findings']}")
    return 0


def command_checklist(args: argparse.Namespace) -> int:
    """Render the responsible-AI checklist."""
    from labkit import load_yaml

    data = load_yaml(args.config)
    markdown = checklist_markdown(data)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    print(f"checklist: {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser with one sub-command per job."""
    parser = argparse.ArgumentParser(
        prog="python -m rai.cli",
        description=(
            "Responsible-AI checks: audit a run, render a model card, detect "
            "leakage and print a responsible-AI checklist."
        ),
    )
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING or ERROR")
    audit_config: dict[str, Any] = {}
    if DEFAULT_AUDIT.exists():
        from labkit import load_yaml

        audit_config = load_yaml(DEFAULT_AUDIT)
    gap_default = float(audit_config.get("slice_gap_threshold", 0.10))
    subparsers = parser.add_subparsers(dest="command", required=True)

    smoke = subparsers.add_parser("smoke", help="run a synthetic audit in seconds")
    smoke.add_argument("--out", default=None, help="output folder (default: outputs/smoke)")
    smoke.set_defaults(func=command_smoke)

    audit = subparsers.add_parser("audit", help="write audit_report.md and MODEL_CARD.md")
    audit.add_argument(
        "--run", dest="run_dir", required=True, help="run folder with predictions.csv"
    )
    audit.add_argument("--meta", default=None, help="metadata CSV with image_id, camera, lighting")
    audit.add_argument("--out", default="reports", help="report folder")
    audit.add_argument("--data", default=None, help="dataset root for leakage checks")
    audit.add_argument("--card", default=None, help="model-card YAML (auto-detected by default)")
    audit.add_argument("--gap-threshold", type=float, default=gap_default, help="slice gap flag")
    audit.set_defaults(func=command_audit)

    card = subparsers.add_parser("card", help="render MODEL_CARD.md from YAML")
    card.add_argument("--config", default=str(DEFAULT_CARD))
    card.add_argument("--out", default=str(MODULE_ROOT / "reports" / "MODEL_CARD.md"))
    card.set_defaults(func=command_card)

    leak = subparsers.add_parser("leak-check", help="find duplicates, shared groups and name leaks")
    leak.add_argument("--data", default=str(MODULE_ROOT / "data" / "leaky_demo"))
    leak.add_argument("--meta", default=None)
    leak.add_argument("--out", default=str(MODULE_ROOT / "reports" / "leakage.md"))
    leak.add_argument("--group-column", default="group")
    leak.add_argument("--split-column", default="split")
    leak.add_argument("--max-distance", type=int, default=6)
    leak.set_defaults(func=command_leak_check)

    checklist = subparsers.add_parser("checklist", help="render the responsible-AI checklist")
    checklist.add_argument("--config", default=str(DEFAULT_CHECKLIST))
    checklist.add_argument("--out", default=str(MODULE_ROOT / "reports" / "checklist.md"))
    checklist.set_defaults(func=command_checklist)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested command and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as error:
        logger.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
