#!/usr/bin/env python
"""Remove generated lab outputs while keeping tracked placeholders.

The repository never commits run artefacts. This script gives learners a safe
reset between experiments: it deletes everything inside each module's
``outputs/`` folder except ``.gitkeep``. Downloaded datasets and committed
report files under ``reports/`` are left alone.

    python labs/scripts/clean_outputs.py
    python labs/scripts/clean_outputs.py --dry-run
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

LABS_ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=LABS_ROOT)
    parser.add_argument("--dry-run", action="store_true", help="List files, delete nothing.")
    args = parser.parse_args(argv)

    removed = 0
    folders = list(args.root.glob("module_*/outputs"))
    folders.extend(args.root.glob("module_*/**/outputs"))
    for outputs in sorted(set(folders)):
        if not outputs.is_dir() or "data" in outputs.parts:
            continue
        for path in sorted(outputs.rglob("*"), key=lambda item: len(item.parts), reverse=True):
            if path.name == ".gitkeep":
                continue
            if path.is_file() or path.is_symlink():
                print(f"{'would remove' if args.dry_run else 'remove'}: {path}")
                if not args.dry_run:
                    path.unlink(missing_ok=True)
                removed += 1
            elif path.is_dir() and not args.dry_run:
                with contextlib.suppress(OSError):
                    path.rmdir()
    print(f"{removed} generated files {'found' if args.dry_run else 'removed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
