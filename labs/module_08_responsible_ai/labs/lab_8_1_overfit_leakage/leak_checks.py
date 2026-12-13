"""Lab 8.1 - run leakage detectors on a dataset with planted leaks.

Run from the module root::

    python labs/lab_8_1_overfit_leakage/leak_checks.py

The script creates ``data/leaky_demo`` on the first run. Every planted group has
one copy in train and one in test, file names contain the class label, and the
metadata records the shared group.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.leakage import (  # noqa: E402
    create_leaky_demo,
    leakage_audit,
    write_leakage_report,
)


def main() -> int:
    """Create the demo if needed, check it and write a Markdown report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(MODULE_ROOT / "data" / "leaky_demo"))
    parser.add_argument("--meta", default=None)
    parser.add_argument(
        "--out", default=str(MODULE_ROOT / "outputs" / "lab_8_1" / "leak_report.md")
    )
    parser.add_argument("--max-distance", type=int, default=6)
    args = parser.parse_args()

    data_root = Path(args.data)
    if not data_root.exists():
        planted = create_leaky_demo(data_root)
        print(f"Created planted-leak demo at {planted['root']}")
    metadata = args.meta or (data_root / "meta.csv")
    audit = leakage_audit(data_root, metadata=metadata, max_distance=args.max_distance)
    report_path = write_leakage_report(audit, args.out)

    print(f"Images scanned: {audit['n_images']}")
    print(f"Exact duplicates across splits: {len(audit['duplicates'])}")
    print(f"Near duplicates across splits:  {len(audit['near_duplicates'])}")
    print(f"Shared groups:                  {len(audit['shared_groups'])}")
    print(f"File names with their label:    {len(audit['filename_leaks'])}")
    print(f"Total findings:                 {audit['findings']}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
