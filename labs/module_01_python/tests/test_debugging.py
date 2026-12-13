"""Execute every debugging solution and confirm it really works.

The broken scripts are run in child processes, so their tracebacks cannot stop
the test session.
"""

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

LAB = Path(__file__).resolve().parents[1] / "labs" / "lab_1_3_coding_techniques"
BROKEN = LAB / "debugging" / "broken"
SOLUTIONS = LAB / "debugging" / "solutions"

BROKEN_EXPECTATIONS = {
    "name_error.py": "NameError",
    "type_error.py": "TypeError",
    "index_error.py": "IndexError",
    "shape_error.py": "ValueError",
    "file_not_found.py": "FileNotFoundError",
}


@pytest.mark.parametrize(("filename", "error_name"), sorted(BROKEN_EXPECTATIONS.items()))
def test_broken_script_raises_the_documented_error(filename: str, error_name: str) -> None:
    result = subprocess.run(
        [sys.executable, str(BROKEN / filename)],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode != 0
    assert error_name in result.stderr


@pytest.mark.parametrize("filename", sorted(BROKEN_EXPECTATIONS))
def test_solution_exists_for_every_broken_script(filename: str) -> None:
    assert (SOLUTIONS / filename).exists()


def _solution(filename: str) -> dict:
    return runpy.run_path(str(SOLUTIONS / filename), run_name="solution")


def test_name_error_solution_returns_total() -> None:
    namespace = _solution("name_error.py")
    assert namespace["total_images"]({"cat": 4, "dog": 6, "bird": 2}) == 12
    assert namespace["main"]() == 12


def test_type_error_solution_formats_the_number() -> None:
    namespace = _solution("type_error.py")
    assert namespace["label_message"](12) == "images found: 12"
    assert namespace["main"]() == "images found: 12"


def test_index_error_solution_checks_the_index() -> None:
    namespace = _solution("index_error.py")
    assert namespace["item_at"](["cat", "dog"], 1) == "dog"
    with pytest.raises(IndexError):
        namespace["item_at"](["cat", "dog"], 2)
    assert namespace["main"]() == "bird"


def test_shape_error_solution_checks_shapes() -> None:
    import numpy as np

    namespace = _solution("shape_error.py")
    result = namespace["add_same_shape"](np.array([1, 2]), np.array([3, 4]))
    assert result.tolist() == [4, 6]
    with pytest.raises(ValueError, match="shapes do not match"):
        namespace["add_same_shape"](np.ones(3), np.ones(4))


def test_file_not_found_solution_handles_missing_and_reads_real_file(tmp_path: Path) -> None:
    namespace = _solution("file_not_found.py")
    labels = tmp_path / "labels.csv"
    labels.write_text("cat\ndog\n\nbird\n", encoding="utf-8")
    assert namespace["read_labels"](labels) == ["cat", "dog", "bird"]
    with pytest.raises(FileNotFoundError, match="labels file not found"):
        namespace["read_labels"](tmp_path / "missing.csv")
    assert namespace["main"]() == []
