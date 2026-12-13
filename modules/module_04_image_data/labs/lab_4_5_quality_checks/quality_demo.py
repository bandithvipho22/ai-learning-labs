"""Lab 4.5: compute quality scores and review the most suspicious images.

Run from the module folder::

    python labs/lab_4_5_quality_checks/quality_demo.py

The demo injects a corrupt, tiny, dark and blurry image into a synthetic pool,
then computes brightness, sharpness, size and aspect ratio for every file. It
writes ``quality.csv``, histograms and a 24-image contact sheet. The raw folder
is never changed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from imgprep.build import build_synthetic
from imgprep.clean import inject_demo_problems
from imgprep.io import iter_images
from imgprep.quality import (
    QualityThresholds,
    contact_sheet,
    flag_counts,
    quality_histograms,
    quality_table,
    save_quality_csv,
    suspicious_images,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
OUTPUT = MODULE_ROOT / "outputs" / "lab_4_5"


def main() -> int:
    """Run the quality demonstration."""
    dataset = OUTPUT / "dataset"
    if dataset.exists():
        shutil.rmtree(dataset)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    build_synthetic(dataset, per_class=20, size=96, seed=9)
    inject_demo_problems(dataset / "raw")

    thresholds = QualityThresholds(
        min_side=48,
        min_brightness=30,
        max_brightness=240,
        min_sharpness=30,
        max_aspect_ratio=3.0,
    )
    paths = list(iter_images(dataset / "raw"))
    frame = quality_table(paths, thresholds, root=dataset)
    quality_path = save_quality_csv(frame, OUTPUT / "quality.csv")

    print(f"Images measured : {len(frame)}")
    print(f"Flagged         : {int((~frame['ok']).sum())}")
    print(f"Flags           : {flag_counts(frame)}")
    print(f"Median bright.  : {frame['brightness'].median():.1f}")
    print(f"Median sharp.   : {frame['sharpness'].median():.1f}")
    print("\nMost suspicious")
    for row in suspicious_images(frame, limit=8).to_dict("records"):
        print(
            f"  {Path(str(row['file'])).name:<32} "
            f"brightness={row['brightness']:<7} sharpness={row['sharpness']:<8} {row['flags']}"
        )

    sheet = contact_sheet(
        frame,
        OUTPUT / "quality_contact_sheet.png",
        root=dataset,
        limit=24,
    )
    histogram = quality_histograms(frame, OUTPUT / "quality_histograms.png")
    print(f"\nQuality CSV : {quality_path}")
    print(f"Contact sheet: {sheet}")
    print(f"Histograms  : {histogram}")
    print(
        "\nThresholds are a conversation, not a law. Look at the lowest 5 percent, "
        "then decide with the team whether to remove, relabel or keep each image."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
