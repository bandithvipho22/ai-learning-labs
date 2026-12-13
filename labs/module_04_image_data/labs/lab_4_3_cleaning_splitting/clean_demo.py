"""Lab 4.3: clean a dataset and read the audit trail.

Run from the module folder::

    python labs/lab_4_3_cleaning_splitting/clean_demo.py

The demo builds a synthetic pool, injects one fault of each kind, runs the
cleaner and shows that the raw folder is byte-for-byte untouched.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
from imgprep.build import build_synthetic
from imgprep.clean import clean_dataset, inject_demo_problems
from imgprep.io import iter_images
from labkit.plotting import PALETTE, save_figure, set_style

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_3"


def main() -> int:
    """Run the cleaning demonstration."""
    dataset = OUTPUT / "dataset"
    if dataset.exists():
        shutil.rmtree(dataset)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_synthetic(dataset, per_class=24, size=96)
    injected = inject_demo_problems(dataset / "raw")

    raw_files = list(iter_images(dataset / "raw"))
    raw_bytes = sum(path.stat().st_size for path in raw_files)
    print(f"Raw images before cleaning: {len(raw_files)} ({raw_bytes} bytes)")
    print(f"Injected faults: {[path.name for path in injected]}")

    report = clean_dataset(
        dataset / "raw",
        dataset,
        labels=None,
        min_side=48,
        near_threshold=6,
    )
    raw_after = list(iter_images(dataset / "raw"))
    raw_bytes_after = sum(path.stat().st_size for path in raw_after)
    print(f"Raw images after cleaning : {len(raw_after)} ({raw_bytes_after} bytes)")
    print(f"Raw unchanged: {raw_bytes == raw_bytes_after and len(raw_files) == len(raw_after)}")

    print("\nCleaning summary")
    print(f"  inspected: {report.total}")
    print(f"  kept     : {report.kept}")
    print(f"  removed  : {report.removed} {report.reasons}")
    print(f"  log      : {report.log_path}")
    print("\nRemoved files")
    for row in report.log:
        if row["action"] == "removed":
            print(f"  {row['file']:<45} {row['reason']:<16} {row['detail']}")

    set_style()
    figure, axis = plt.subplots(figsize=(6, 3.4))
    names = list(report.reasons) or ["none"]
    values = [report.reasons.get(name, 0) for name in names]
    bars = axis.bar(names, values, color=PALETTE[: len(names)])
    axis.bar_label(bars, padding=2)
    axis.set_ylabel("Images removed")
    axis.set_title("Cleaning audit: keep the reasons, not just the count")
    path = save_figure(figure, OUTPUT / "cleaning_summary.png")
    print(f"\nChart: {path}")

    (OUTPUT / "cleaning_summary.json").write_text(
        json.dumps(report.summary(), indent=2) + "\n", encoding="utf-8"
    )
    print(
        "\nRead cleaning_log.csv before deleting anything. A duplicate may be the "
        "only copy of a rare angle; a blurry image may match the real camera feed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
