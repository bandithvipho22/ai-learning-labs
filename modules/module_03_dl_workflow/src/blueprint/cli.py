"""Command-line interface for the workflow module.

Examples::

    python -m blueprint.cli canvas --canvas configs/canvas_invoice.yaml
    python -m blueprint.cli agreement \\
        --a labs/lab_3_2_data_strategy/data/annotator_a.csv \\
        --b labs/lab_3_2_data_strategy/data/annotator_b.csv
    python -m blueprint.cli split --metadata labs/lab_3_2_data_strategy/data/metadata.csv --strategy group
    python -m blueprint.cli checklist --checklist configs/data_checklist.yaml
    python -m blueprint.cli pipeline --config configs/pipeline_smoke.yaml
    python -m blueprint.cli smoke
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = MODULE_ROOT / "outputs"


def _configure_logging(verbose: bool = False) -> None:
    """Set the shared logging format."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _write(path: Path, text: str) -> Path:
    """Write UTF-8 text, creating parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def command_canvas(args: argparse.Namespace) -> int:
    """Validate and render one or more canvases."""
    from blueprint.canvas import load_canvas, render_markdown, render_png, validate_canvas

    output = Path(args.out)
    status = 0
    for raw in args.canvas:
        path = Path(raw)
        canvas = load_canvas(path)
        check = validate_canvas(canvas)
        markdown_path = _write(output / f"{path.stem}.md", render_markdown(canvas, check))
        png_path = render_png(canvas, output / f"{path.stem}.png", check)
        print(f"{path.name}: {check.summary()}")
        print(f"  markdown: {markdown_path}")
        print(f"  image   : {png_path}")
        for message in check.errors:
            print(f"  ERROR: {message}")
        for message in check.warnings:
            print(f"  WARN : {message}")
        if not check.ok:
            status = 1
    return status


def command_agreement(args: argparse.Namespace) -> int:
    """Compare two annotation CSVs and save a report plus plot."""
    from blueprint.agreement import agreement_report, compare_files, plot_confusion

    result = compare_files(args.a, args.b)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    report_path = _write(output / "agreement.md", agreement_report(result))
    plot_path = plot_confusion(result, output / "agreement_confusion.png")
    print(f"Compared {result.n_items} images")
    print(f"Percent agreement: {result.percent_agreement:.1%}")
    print(f"Cohen's kappa    : {result.kappa:.3f} ({result.interpretation})")
    print(f"Next action      : {result.action}")
    print(f"Report: {report_path}")
    print(f"Plot  : {plot_path}")
    if args.fail_below is not None and result.kappa < args.fail_below:
        print(f"FAIL: kappa {result.kappa:.3f} is below {args.fail_below:.2f}")
        return 1
    return 0


def command_split(args: argparse.Namespace) -> int:
    """Plan a split from a metadata CSV and check leakage."""
    from blueprint.splits import (
        check_leakage,
        load_metadata,
        plan_split,
        split_summary,
        write_split_csvs,
    )

    frame = load_metadata(args.metadata)
    planned, reason = plan_split(
        frame,
        strategy=args.strategy,
        fractions={"train": args.train, "val": args.val, "test": args.test},
        seed=args.seed,
        group_column=args.group_column,
        date_column=args.date_column,
    )
    summary = split_summary(planned)
    leakage = check_leakage(
        planned,
        group_column=args.group_column,
        raise_on_error=args.strict,
    )
    output = Path(args.out)
    written = write_split_csvs(planned, output)
    _write(
        output / "split_reason.md",
        "\n".join(
            [
                "# Split plan",
                "",
                f"- Strategy: **{args.strategy}**",
                f"- Reason: {reason}",
                f"- Counts: {summary['counts']}",
                f"- Proportions: {summary['proportions']}",
                f"- Leakage check: {'PASS' if leakage['ok'] else 'FAIL'}",
                "",
            ]
        ),
    )
    print(f"Strategy: {args.strategy}")
    print(f"Reason  : {reason}")
    print(f"Counts  : {summary['counts']}")
    print(f"Leakage : {'PASS' if leakage['ok'] else 'FAIL'}")
    for split, path in written.items():
        print(f"  {split:<5} -> {path}")
    if not leakage["ok"]:
        print(f"  overlapping files : {leakage['overlap_files'][:5]}")
        print(f"  overlapping groups: {leakage['overlap_groups'][:5]}")
    return 0 if leakage["ok"] else 1


def command_checklist(args: argparse.Namespace) -> int:
    """Validate a data-strategy checklist YAML."""
    from blueprint.splits import checklist_markdown, load_checklist, validate_checklist

    checklist = load_checklist(args.checklist)
    validation = validate_checklist(checklist)
    output = Path(args.out)
    path = _write(output / "data_checklist_report.md", checklist_markdown(checklist, validation))
    print(f"Checklist: {'PASS' if validation['ok'] else 'FAIL'}")
    for message in validation["errors"]:
        print(f"  ERROR: {message}")
    for message in validation["warnings"]:
        print(f"  WARN : {message}")
    print(f"Report: {path}")
    return 0 if validation["ok"] else 1


def command_pipeline(args: argparse.Namespace) -> int:
    """Run the seven-stage lifecycle."""
    from blueprint.pipeline import Pipeline, load_config, run_pipeline

    if args.config:
        config = load_config(args.config)
        if args.run_dir:
            result = Pipeline(config, args.run_dir).run()
        else:
            result = run_pipeline(config, output_root=args.out)
    else:
        from blueprint.pipeline import smoke_config

        result = run_pipeline(smoke_config(MODULE_ROOT), output_root=args.out)

    print(f"Run folder : {result.run_dir}")
    print(f"Status     : {'stopped' if result.stopped else 'complete'}")
    for stage in result.stages:
        print(f"  {stage.name:<13} {stage.status:<8} {stage.seconds:6.2f}s")
    print(f"Metrics    : {result.metrics}")
    if result.stopped:
        print(f"LOOP BACK  : {result.recommendation['headline']}")
        print(f"Action     : {result.recommendation['action']}")
    print(f"Manifest   : {result.manifest_path}")
    print(f"Lifecycle  : {result.lifecycle_path}")
    return 0


def command_smoke(args: argparse.Namespace) -> int:
    """Run the pipeline on a tiny synthetic dataset."""
    from blueprint.pipeline import run_pipeline, smoke_config

    output = Path(args.out) if args.out else DEFAULT_OUTPUT / "smoke"
    result = run_pipeline(smoke_config(MODULE_ROOT), output_root=output)
    done = sum(1 for stage in result.stages if stage.status == "done")
    print(f"Smoke run folder: {result.run_dir}")
    print(f"Stages done     : {done}/7")
    print(f"Validation acc. : {result.metrics.get('val_accuracy')}")
    print(f"Artifacts       : {result.manifest_path}")
    print(f"Lifecycle       : {result.lifecycle_path}")
    return 0 if done == 7 else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with every verb."""
    parser = argparse.ArgumentParser(
        prog="blueprint",
        description=(
            "Plan, check and run the deep learning workflow. Verbs: canvas (validate "
            "and render a problem canvas), agreement (Cohen's kappa), split (split "
            "planner with leakage check), checklist (data strategy), pipeline (seven "
            "stages), smoke (tiny CPU demo)."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="show debug logging")
    subparsers = parser.add_subparsers(dest="verb", required=True)

    canvas = subparsers.add_parser("canvas", help="validate and render problem canvases")
    canvas.add_argument("--canvas", nargs="+", required=True, help="YAML canvas file(s)")
    canvas.add_argument("--out", default=str(DEFAULT_OUTPUT / "canvas"), help="output folder")
    canvas.set_defaults(func=command_canvas)

    agreement = subparsers.add_parser("agreement", help="compare two annotator CSVs")
    agreement.add_argument("--a", required=True, help="annotator A CSV")
    agreement.add_argument("--b", required=True, help="annotator B CSV")
    agreement.add_argument("--out", default=str(DEFAULT_OUTPUT / "agreement"), help="output folder")
    agreement.add_argument("--fail-below", type=float, default=None, help="exit 1 below this kappa")
    agreement.set_defaults(func=command_agreement)

    split = subparsers.add_parser("split", help="plan train/validation/test splits")
    split.add_argument("--metadata", required=True, help="metadata CSV")
    split.add_argument(
        "--strategy", choices=["random", "stratified", "group", "time"], default="stratified"
    )
    split.add_argument("--out", default=str(DEFAULT_OUTPUT / "splits"), help="output folder")
    split.add_argument("--train", type=float, default=0.7)
    split.add_argument("--val", type=float, default=0.15)
    split.add_argument("--test", type=float, default=0.15)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--group-column", default="group")
    split.add_argument("--date-column", default="date")
    split.add_argument("--strict", action="store_true", help="raise on leakage")
    split.set_defaults(func=command_split)

    checklist = subparsers.add_parser("checklist", help="validate a data strategy checklist")
    checklist.add_argument("--checklist", required=True, help="YAML checklist")
    checklist.add_argument("--out", default=str(DEFAULT_OUTPUT / "checklist"), help="output folder")
    checklist.set_defaults(func=command_checklist)

    pipeline = subparsers.add_parser("pipeline", help="run the seven lifecycle stages")
    pipeline.add_argument("--config", help="pipeline YAML; omit for the smoke config")
    pipeline.add_argument("--out", default=str(DEFAULT_OUTPUT), help="output root")
    pipeline.add_argument("--run-dir", help="explicit run folder")
    pipeline.set_defaults(func=command_pipeline)

    smoke = subparsers.add_parser("smoke", help="tiny synthetic seven-stage run")
    smoke.add_argument("--out", default=None, help="output root (default outputs/smoke)")
    smoke.set_defaults(func=command_smoke)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Optional argument list for tests; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
