"""End-to-end pipeline tests on the synthetic task (CPU, no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from blueprint import cli
from blueprint.manifest import verify_manifest
from blueprint.pipeline import (
    STAGE_NAMES,
    Pipeline,
    load_config,
    recommend_next_step,
    smoke_config,
)

MODULE_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def success_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the smoke pipeline once for all pipeline tests."""
    config = smoke_config(MODULE_ROOT)
    config.update({"per_class": 20, "epochs": 2, "target_accuracy": 0.5})
    run_dir = tmp_path_factory.mktemp("pipeline") / "run_success"
    result = Pipeline(config, run_dir).run()
    return result.run_dir


def test_stage_declarations_cover_seven_stages() -> None:
    """The lifecycle is exactly the seven handbook stages."""
    assert len(STAGE_NAMES) == 7
    from blueprint.pipeline import STAGE_INPUTS, STAGE_OUTPUTS

    assert set(STAGE_INPUTS) == set(STAGE_NAMES)
    assert set(STAGE_OUTPUTS) == set(STAGE_NAMES)
    for name in STAGE_NAMES:
        assert STAGE_INPUTS[name]
        assert STAGE_OUTPUTS[name]


def test_recommendation_lookup_table() -> None:
    """Misses are classified by how far below target the model landed."""
    assert recommend_next_step(0.30, 0.90)["action"] == "check_labels"
    assert recommend_next_step(0.70, 0.90)["action"] == "add_data"
    assert recommend_next_step(0.86, 0.90)["action"] == "regularise"
    assert recommend_next_step(0.95, 0.90)["action"] == "regularise"
    with pytest.raises(ValueError):
        recommend_next_step(0.5, 0.0)


def test_pipeline_writes_all_artefacts(success_run: Path) -> None:
    """Every stage left the file it promised."""
    for name in (
        "problem_canvas.md",
        "labels.csv",
        "splits.csv",
        "dataset_summary.json",
        "model.pt",
        "training_log.json",
        "metrics.json",
        "run_summary.json",
        "deploy_stub.md",
        "deploy_stub.json",
        "monitor_stub.md",
        "monitoring_plan.json",
        "lifecycle.md",
        "artifacts.json",
        "recommendation.json",
    ):
        assert (success_run / name).exists(), name
    assert (success_run / "dataset" / "train").exists()
    assert (success_run / "dataset" / "val").exists()
    assert (success_run / "dataset" / "test").exists()


def test_pipeline_completes_when_target_is_reachable(success_run: Path) -> None:
    """The smoke target of 0.5 is met and no stage is skipped."""
    manifest = json.loads((success_run / "artifacts.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert [stage["status"] for stage in manifest["stages"]] == ["done"] * 7
    metrics = json.loads((success_run / "metrics.json").read_text(encoding="utf-8"))
    assert 0.0 <= metrics["val_accuracy"] <= 1.0
    assert metrics["target_accuracy"] == 0.5
    assert isinstance(metrics["meets_target"], bool)


def test_manifest_hashes_every_artefact(success_run: Path) -> None:
    """The manifest verifies immediately after the run."""
    report = verify_manifest(success_run)
    assert report["ok"], report
    manifest = json.loads((success_run / "artifacts.json").read_text(encoding="utf-8"))
    paths = {record["path"] for record in manifest["artifacts"]}
    assert "model.pt" in paths
    assert "lifecycle.md" in paths
    assert "artifacts.json" not in paths
    assert all(len(record["sha256"]) == 64 for record in manifest["artifacts"])


def test_lifecycle_markdown_has_mermaid(success_run: Path) -> None:
    """The lifecycle note is both readable and drawable."""
    text = (success_run / "lifecycle.md").read_text(encoding="utf-8")
    assert "```mermaid" in text
    assert "flowchart LR" in text
    for node in (
        "define",
        "collect",
        "prepare",
        "build",
        "evaluate",
        "deploy_stub",
        "monitor_stub",
    ):
        assert node in text
    assert "Stage artefacts" in text


def test_target_miss_stops_pipeline_with_recommendation(tmp_path: Path) -> None:
    """An untrained model misses 0.95 and the pipeline loops back."""
    config = load_config(MODULE_ROOT / "configs" / "pipeline_stop_demo.yaml")
    result = Pipeline(config, tmp_path / "run_stopped").run()
    assert result.stopped
    assert result.recommendation["action"] in {"check_labels", "add_data"}
    assert result.metrics["val_accuracy"] < 0.95
    statuses = [stage.status for stage in result.stages]
    assert statuses[:5] == ["done"] * 5
    assert statuses[5:] == ["skipped", "skipped"]
    text = (result.run_dir / "lifecycle.md").read_text(encoding="utf-8")
    assert "accuracy below target" in text
    assert "Loop back" in text
    assert (result.run_dir / "recommendation.json").exists()
    assert verify_manifest(result.run_dir)["ok"]


def test_cli_smoke_runs(tmp_path: Path) -> None:
    """The documented `python -m blueprint.cli smoke` path works."""
    code = cli.main(["smoke", "--out", str(tmp_path)])
    assert code == 0
    runs = list(tmp_path.glob("run_*"))
    assert len(runs) == 1
    assert (runs[0] / "artifacts.json").exists()


def test_cli_canvas_via_main(tmp_path: Path) -> None:
    """The canvas verb returns 0 for a valid canvas and renders both files."""
    code = cli.main(
        [
            "canvas",
            "--canvas",
            str(MODULE_ROOT / "configs" / "canvas_invoice.yaml"),
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "canvas_invoice.md").exists()
    assert (tmp_path / "canvas_invoice.png").exists()


def test_cli_agreement_via_main(tmp_path: Path) -> None:
    """The agreement verb writes a report and a plot."""
    data = MODULE_ROOT / "labs" / "lab_3_2_data_strategy" / "data"
    code = cli.main(
        [
            "agreement",
            "--a",
            str(data / "annotator_a.csv"),
            "--b",
            str(data / "annotator_b.csv"),
            "--out",
            str(tmp_path),
        ]
    )
    assert code == 0
    assert (tmp_path / "agreement.md").exists()
    assert (tmp_path / "agreement_confusion.png").exists()
