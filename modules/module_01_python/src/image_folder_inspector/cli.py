"""Command line interface for the image folder inspector.

Run ``python -m image_folder_inspector.cli --help`` to see the verbs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from image_folder_inspector.sample_data import DEFAULT_CLASSES, generate_sample
from image_folder_inspector.scan import IMAGE_EXTENSIONS, scan_folder, write_csv
from image_folder_inspector.stats import format_summary, save_summary, summarise

LOGGER = logging.getLogger("image_folder_inspector")
LOG_FORMAT = "%(levelname)s %(name)s: %(message)s"
MODULE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "inspector.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with all CLI verbs.

    Returns:
        Configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="image_folder_inspector.cli",
        description=(
            "Inspect an ImageFolder dataset. 'sample' writes synthetic images, "
            "'scan' writes a CSV plus a JSON summary, and 'smoke' does both."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="Show debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample = subparsers.add_parser("sample", help="Generate synthetic sample images.")
    sample.add_argument("--root", default="data/sample", help="Destination folder.")
    sample.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="Class folder names.",
    )
    sample.add_argument("--per-class", type=int, default=8, help="Images per class.")
    sample.add_argument("--size", type=int, default=96, help="Image side in pixels.")
    sample.add_argument("--seed", type=int, default=7, help="Random seed.")
    sample.add_argument(
        "--no-problems",
        action="store_true",
        help="Do not add the broken and tiny demo files.",
    )

    scan = subparsers.add_parser("scan", help="Scan a folder, write CSV and summary.")
    scan.add_argument("--path", default=None, help="ImageFolder root to scan.")
    scan.add_argument("--out", default=None, help="Destination CSV path.")
    scan.add_argument("--json-out", default=None, help="Optional destination summary JSON.")
    scan.add_argument(
        "--config",
        default=None,
        help=f"YAML defaults (default: {DEFAULT_CONFIG}).",
    )
    scan.add_argument(
        "--extensions",
        nargs="+",
        default=None,
        help="Image extensions to keep.",
    )
    scan.add_argument(
        "--min-side",
        type=int,
        default=None,
        help="Flag images shorter than this many pixels as tiny.",
    )

    smoke = subparsers.add_parser(
        "smoke",
        help="Generate sample data and scan it into outputs/smoke.",
    )
    smoke.add_argument("--root", default="data/sample", help="Sample data folder.")
    smoke.add_argument(
        "--out",
        default="outputs/smoke/summary.csv",
        help="Destination CSV path.",
    )
    return parser


def _load_config(path: str | Path | None) -> dict[str, Any]:
    """Read the optional YAML config, returning an empty mapping if absent.

    Args:
        path: Config path or ``None`` to use :data:`DEFAULT_CONFIG`.

    Returns:
        Parsed config mapping, or an empty dictionary when the file is missing.
    """
    from labkit import load_yaml

    chosen = Path(path) if path else DEFAULT_CONFIG
    if not chosen.exists():
        LOGGER.warning("Config %s not found; using built-in defaults.", chosen)
        return {}
    return load_yaml(chosen)


def _config_path(config: dict[str, Any], *keys: str, default: str) -> Path:
    """Read a path from config and resolve relative entries against the module root."""
    value: Any = config
    for key in keys:
        value = value.get(key, {}) if isinstance(value, dict) else {}
    if not isinstance(value, str) or not value:
        value = default
    path = Path(value)
    return path if path.is_absolute() else MODULE_ROOT / path


def _summary_path(out: Path, override: str | None) -> Path:
    """Return the summary JSON path for a CSV destination."""
    if override:
        return Path(override)
    return out.with_suffix(".json")


def _command_sample(args: argparse.Namespace) -> int:
    """Generate the synthetic sample dataset."""
    info = generate_sample(
        root=args.root,
        classes=args.classes,
        per_class=args.per_class,
        size=args.size,
        seed=args.seed,
        inject_problems=not args.no_problems,
    )
    print(f"Sample data: {info['root']}")
    print(f"Counts     : {info['counts']}")
    if info["problem_files"]:
        print(f"Problems   : {info['problem_files']}")
    return 0


def _command_scan(args: argparse.Namespace) -> int:
    """Scan a folder and write the CSV and JSON summary."""
    config = _load_config(args.config)
    default_path = _config_path(config, "data", "path", default="data/sample")
    default_out = _config_path(config, "output", "csv", default="outputs/summary.csv")
    path = Path(args.path) if args.path else default_path
    out = Path(args.out) if args.out else default_out
    extensions = tuple(
        args.extensions or config.get("data", {}).get("extensions", IMAGE_EXTENSIONS)
    )
    min_side = args.min_side or int(config.get("image", {}).get("min_side", 16))

    try:
        records = scan_folder(path, extensions=extensions, min_side=min_side)
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"ERROR {exc}")
        return 2

    write_csv(records, out)
    summary = summarise(records)
    summary_path = _summary_path(out, args.json_out)
    save_summary(summary, summary_path)

    print(format_summary(summary))
    print(f"CSV     : {out}")
    print(f"Summary : {summary_path}")
    return 0


def _command_smoke(args: argparse.Namespace) -> int:
    """Generate fresh synthetic data and scan it."""
    info = generate_sample(root=args.root, inject_problems=True)
    print(f"Generated {info['root']}")
    scan_args = argparse.Namespace(
        path=info["root"],
        out=args.out,
        json_out=None,
        config=None,
        extensions=None,
        min_side=None,
    )
    return _command_scan(scan_args)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Optional argument list, mainly for tests.

    Returns:
        Process exit code: 0 on success, 2 for a bad folder.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format=LOG_FORMAT,
    )
    if args.command == "sample":
        return _command_sample(args)
    if args.command == "scan":
        return _command_scan(args)
    return _command_smoke(args)


if __name__ == "__main__":
    raise SystemExit(main())
