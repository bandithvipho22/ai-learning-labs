"""Tests for the Lab 1.1 environment checker."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CHECK_ENV = (
    Path(__file__).resolve().parents[1] / "labs" / "lab_1_1_environment_setup" / "check_env.py"
)


def test_check_env_runs_and_reports_expected_rows() -> None:
    result = subprocess.run(
        [sys.executable, str(CHECK_ENV), "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    payload = json.loads(result.stdout)
    assert result.returncode == 0
    assert payload["status"] in {"PASS", "WARN"}
    names = {check["name"] for check in payload["checks"]}
    assert {"Python", "Operating system", "Virtual environment", "torch", "CUDA", "GPU"} <= names
    for check in payload["checks"]:
        assert check["status"] in {"PASS", "WARN", "FAIL"}
        assert check["detail"]
        if check["status"] in {"WARN", "FAIL"}:
            assert check["fix"], check


def test_status_helpers(load_script) -> None:
    module = load_script("check_env", CHECK_ENV)
    check = module.Check
    assert module.worst_status([check("a", "PASS", "ok")]) == "PASS"
    assert module.worst_status([check("a", "PASS", "ok"), check("b", "WARN", "hmm")]) == "WARN"
    assert module.worst_status([check("a", "WARN", "hmm"), check("b", "FAIL", "bad")]) == "FAIL"
    table = module.render_table([check("Python", "PASS", "3.13.0")])
    assert "Check" in table
    assert "Fix hint" in table
    assert "Python" in table
    assert module._version_tuple("2.15.0+cpu") == (2, 15, 0)
