"""Tag reviewed mistakes in a CSV.

Run the review sheet:

    python labs/lab_7_3_error_analysis_comparison/error_tagger.py --pred outputs/lab_7_3/predictions.npz

Set one tag after looking at an image:

    python labs/lab_7_3_error_analysis_comparison/error_tagger.py \
        --pred outputs/lab_7_3/predictions.npz --rank 1 --tag "label error" \
        --notes "actually a dog"

Tags are one of: label error, hard image, class overlap, other.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from evaltk.errors import (
    TAG_OPTIONS,
    set_tag,
    summarise_tags,
    tag_summary_chart,
    write_error_tags,
)
from evaltk.predictions import load_predictions

MODULE_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("error_tagger")


def main(argv: list[str] | None = None) -> int:
    """Write, update and summarise the error tag sheet."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Create and update the error tag sheet.")
    parser.add_argument("--pred", type=Path, required=True, help="Prediction archive.")
    parser.add_argument(
        "--out",
        type=Path,
        default=MODULE_ROOT / "outputs" / "lab_7_3",
        help="Folder for error_tags.csv and the chart.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Mistakes in the sheet.")
    parser.add_argument("--overwrite", action="store_true", help="Replace the sheet.")
    parser.add_argument("--rank", type=int, help="Row rank to update.")
    parser.add_argument("--tag", choices=TAG_OPTIONS, help="New tag for --rank.")
    parser.add_argument("--notes", default="", help="Free-text note for --rank.")
    args = parser.parse_args(argv)

    predictions = load_predictions(args.pred)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "error_tags.csv"
    if args.rank is not None:
        if args.tag is None:
            logger.error("--rank needs --tag.")
            return 2
        set_tag(path, rank=args.rank, tag=args.tag, notes=args.notes)
        logger.info("Updated rank %d to %r", args.rank, args.tag)
    else:
        write_error_tags(predictions, path, top_k=args.top_k, overwrite=args.overwrite)
        logger.info("Tag sheet: %s", path)

    summary = summarise_tags(path)
    chart = tag_summary_chart(path, args.out / "error_tag_summary.png")
    print(summary.to_string(index=False))
    print(f"\nChart: {chart}")
    print(
        "\nOpen the gallery in outputs/lab_7_3, look at each file, then set the tag. "
        "Start with the confident mistakes: they are the most likely label errors."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
