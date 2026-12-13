"""Propose four split strategies, write their CSVs and check leakage.

Run from the module folder::

    python labs/lab_3_2_data_strategy/split_plan.py
"""

from __future__ import annotations

from pathlib import Path

from blueprint.splits import (
    check_leakage,
    checklist_markdown,
    load_checklist,
    load_metadata,
    plan_split,
    split_summary,
    validate_checklist,
    write_split_csvs,
)

MODULE_ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
OUTPUT = MODULE_ROOT / "outputs" / "lab_3_2" / "splits"
FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def main() -> int:
    """Run the planner and print the reason for each strategy."""
    frame = load_metadata(DATA / "metadata.csv")
    print(f"Metadata rows: {len(frame)}")
    print(frame.head(3).to_string(index=False))
    print()

    for strategy in ("random", "stratified", "group", "time"):
        planned, reason = plan_split(
            frame,
            strategy=strategy,
            fractions=FRACTIONS,
            seed=42,
            group_column="group",
            date_column="date",
        )
        summary = split_summary(planned)
        leakage = check_leakage(planned, group_column="group", raise_on_error=False)
        written = write_split_csvs(planned, OUTPUT / strategy)
        print(f"[{strategy}] {reason}")
        print(f"  counts     : {summary['counts']}")
        print(f"  proportions: {summary['proportions']}")
        print(f"  leakage    : {'PASS' if leakage['ok'] else 'FAIL'}")
        if leakage["overlap_groups"]:
            print(
                "  note: groups cross splits under a non-group strategy. "
                f"Shared groups: {leakage['overlap_groups'][:4]}"
            )
        print(f"  files      : {written['train'].parent}")

    checklist_path = MODULE_ROOT / "configs" / "data_checklist.yaml"
    checklist = load_checklist(checklist_path)
    validation = validate_checklist(checklist)
    (OUTPUT / "data_checklist.md").write_text(
        checklist_markdown(checklist, validation), encoding="utf-8"
    )
    print(f"\nChecklist {checklist_path.name}: {'PASS' if validation['ok'] else 'FAIL'}")
    for message in validation["errors"]:
        print(f"  ERROR {message}")
    for message in validation["warnings"]:
        print(f"  WARN  {message}")

    print(
        "\nOnly the group-aware plan guarantees that images from one camera stay "
        "together. The other plans can leak near-duplicates and inflate the test score."
    )
    print(f"Outputs: {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
