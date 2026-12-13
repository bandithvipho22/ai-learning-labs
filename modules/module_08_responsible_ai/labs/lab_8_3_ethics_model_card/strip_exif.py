"""Lab 8.3 - strip EXIF and GPS from a demo photo.

Run from the module root::

    python labs/lab_8_3_ethics_model_card/strip_exif.py

The first run creates ``data/privacy_demo/photo_with_gps.jpg`` with a camera
model, a timestamp and GPS coordinates. The cleaned copy is written to
``outputs/lab_8_3/clean/`` and a before/after report is generated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[2]
SRC = MODULE_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rai.privacy import (  # noqa: E402
    metadata_report,
    render_privacy_report,
    strip_exif,
)


def create_demo_photo(path: Path) -> Path:
    """Write a small JPEG carrying camera, time and GPS EXIF fields.

    Args:
        path: Destination image.

    Returns:
        The written path.
    """
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (320, 240), (70, 120, 170))
    exif = Image.Exif()
    exif[0x010F] = "DemoPhone"
    exif[0x0110] = "DemoPhone 12"
    exif[0x0132] = "2026:12:01 09:30:00"
    exif[0x013B] = "A. Learner"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = 51.5074
    gps[3] = "W"
    gps[4] = 0.1278
    image.save(path, exif=exif, quality=92)
    return path


def main() -> int:
    """Clean the demo image and print a before/after summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default=str(MODULE_ROOT / "data" / "privacy_demo" / "photo_with_gps.jpg")
    )
    parser.add_argument("--out", default=str(MODULE_ROOT / "outputs" / "lab_8_3"))
    args = parser.parse_args()

    source = Path(args.input)
    if not source.exists():
        create_demo_photo(source)
        print(f"Created demo photo with GPS: {source}")

    out_dir = Path(args.out)
    destination = out_dir / "clean" / source.name
    report = strip_exif(source, destination)
    before = metadata_report(source)
    after = metadata_report(destination)

    report_path = out_dir / "privacy_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_privacy_report([report]), encoding="utf-8")
    (out_dir / "privacy_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Source:  {source}")
    print(f"Cleaned: {destination}")
    print(f"EXIF tags before: {len(before['exif_tags']) + len(before['gps_tags'])}")
    print(f"EXIF tags after:  {len(after['exif_tags']) + len(after['gps_tags'])}")
    print(f"GPS before: {before['gps']}")
    print(f"GPS after:  {after['gps']}")
    print(f"Removed: {', '.join(report['removed_tags']) or 'none'}")
    print(f"Verified clean: {report['verified']}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
