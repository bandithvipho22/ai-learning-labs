from pathlib import Path

import pandas as pd
import yaml

from rai.cli import main

MODULE_ROOT = Path(__file__).resolve().parents[1]


def _run_folder(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "run"
    run.mkdir()
    rows = []
    for index in range(20):
        camera = "phone" if index < 10 else "webcam"
        correct = index < 10 or index < 18
        rows.append(
            {
                "image_id": f"test/cat/img_{index:03d}.png",
                "y_true": "cat",
                "y_pred": "cat" if correct else "dog",
                "confidence": 0.9 if correct else 0.4,
                "camera": camera,
                "lighting": "bright",
            }
        )
    predictions = pd.DataFrame(rows)
    predictions.to_csv(run / "predictions.csv", index=False)
    meta = predictions[["image_id", "camera", "lighting"]]
    meta_path = tmp_path / "meta.csv"
    meta.to_csv(meta_path, index=False)
    card = yaml.safe_load((MODULE_ROOT / "configs" / "model_card.yaml").read_text(encoding="utf-8"))
    (run / "model_card.yaml").write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    return run, meta_path


def test_audit_writes_report_and_model_card(tmp_path: Path) -> None:
    run, meta_path = _run_folder(tmp_path)
    exit_code = main(
        ["audit", "--run", str(run), "--meta", str(meta_path), "--out", str(tmp_path / "reports")]
    )
    assert exit_code == 0
    report = tmp_path / "reports" / "audit_report.md"
    card = tmp_path / "reports" / "MODEL_CARD.md"
    assert report.exists() and card.exists()
    text = report.read_text(encoding="utf-8")
    assert "## Overall metrics" in text
    assert "## Slice performance" in text
    assert "camera" in text
    assert "FLAGGED" in text
    assert (tmp_path / "reports" / "audit_report.json").exists()


def test_audit_reports_missing_predictions(tmp_path: Path) -> None:
    exit_code = main(
        ["audit", "--run", str(tmp_path / "empty"), "--out", str(tmp_path / "reports")]
    )
    assert exit_code == 2


def test_audit_tolerates_unmatched_metadata(tmp_path: Path) -> None:
    run, meta_path = _run_folder(tmp_path)
    meta = pd.read_csv(meta_path)
    meta["image_id"] = [f"other/{index}" for index in range(len(meta))]
    meta.to_csv(meta_path, index=False)
    exit_code = main(
        ["audit", "--run", str(run), "--meta", str(meta_path), "--out", str(tmp_path / "reports")]
    )
    assert exit_code == 0
    text = (tmp_path / "reports" / "audit_report.md").read_text(encoding="utf-8")
    assert "Slices were not computed" in text


def test_smoke_end_to_end(tmp_path: Path) -> None:
    exit_code = main(["smoke", "--out", str(tmp_path / "smoke")])
    assert exit_code == 0
    reports = tmp_path / "smoke" / "reports"
    assert (reports / "audit_report.md").exists()
    assert (reports / "MODEL_CARD.md").exists()
    assert (reports / "review_policy.json").exists()


def test_leak_check_cli_creates_demo(tmp_path: Path) -> None:
    data_root = tmp_path / "leaky"
    exit_code = main(
        [
            "leak-check",
            "--data",
            str(data_root),
            "--out",
            str(tmp_path / "leakage.md"),
        ]
    )
    assert exit_code == 0
    assert (data_root / "meta.csv").exists()
    text = (tmp_path / "leakage.md").read_text(encoding="utf-8")
    assert "# Leakage check report" in text
    assert "Exact duplicates across splits" in text


def test_checklist_cli(tmp_path: Path) -> None:
    out = tmp_path / "checklist.md"
    exit_code = main(
        [
            "checklist",
            "--config",
            str(MODULE_ROOT / "configs" / "checklist.yaml"),
            "--out",
            str(out),
        ]
    )
    assert exit_code == 0
    assert "[x] PASS" in out.read_text(encoding="utf-8")
