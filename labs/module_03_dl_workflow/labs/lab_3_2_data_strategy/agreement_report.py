"""Compare two annotators and write a report, a table and a confusion plot.

Run from the module folder::

    python labs/lab_3_2_data_strategy/agreement_report.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from blueprint.agreement import (
    KAPPA_TABLE,
    agreement_report,
    compare_files,
    plot_confusion,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
OUTPUT = MODULE_ROOT / "outputs" / "lab_3_2"


def main() -> int:
    """Run the agreement analysis and save every artefact."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    result = compare_files(DATA / "annotator_a.csv", DATA / "annotator_b.csv")

    print(f"Images compared : {result.n_items}")
    print(f"Percent agreement: {result.percent_agreement:.1%}")
    print(f"Cohen's kappa    : {result.kappa:.3f} ({result.interpretation})")
    print(f"Next action      : {result.action}")
    print("\nConfusion matrix (rows = annotator A, columns = annotator B):")
    print(result.matrix.to_string())

    (OUTPUT / "agreement.md").write_text(agreement_report(result), encoding="utf-8")
    plot_confusion(result, OUTPUT / "agreement_confusion.png")
    pd.DataFrame(
        [
            {"kappa_lower": lower, "kappa_upper": upper, "interpretation": band, "action": action}
            for lower, upper, band, action in KAPPA_TABLE
        ]
    ).to_csv(OUTPUT / "kappa_interpretation.csv", index=False)
    result.matrix.to_csv(OUTPUT / "annotator_confusion.csv")

    print(f"\nReport  : {OUTPUT / 'agreement.md'}")
    print(f"Plot    : {OUTPUT / 'agreement_confusion.png'}")
    print(f"Table   : {OUTPUT / 'kappa_interpretation.csv'}")
    print(
        "\nRead it like this: 82.5 percent agreement sounds high, but chance alone "
        "would produce a lot of it with four balanced classes. Kappa removes that."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
