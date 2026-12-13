"""Tests for the Lab 1.3 Python, OOP, NumPy and pandas modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from labkit import make_synthetic_imagefolder

LAB = Path(__file__).resolve().parents[1] / "labs" / "lab_1_3_coding_techniques"


@pytest.fixture(scope="module")
def basics(load_script):
    return load_script("lab_basics", LAB / "basics.py")


@pytest.fixture(scope="module")
def oop_dataset(load_script):
    return load_script("lab_oop_dataset", LAB / "oop_dataset.py")


@pytest.fixture(scope="module")
def numpy_pandas(load_script):
    return load_script("lab_numpy_pandas", LAB / "numpy_pandas.py")


def test_basics_functions(basics, capsys) -> None:
    assert basics.mean([2, 4, 6]) == 4
    with pytest.raises(ValueError):
        basics.mean([])
    described = basics.describe([118, 121, 97, 140], name="brightness")
    assert described["count"] == 4
    assert described["min"] == 97
    assert described["max"] == 140
    assert "brightness" in capsys.readouterr().out
    assert basics.rare_classes({"cat": 520, "dog": 480, "bird": 90}) == ["bird"]
    assert basics.squares(5) == [0, 1, 4, 9, 16]
    assert basics.flatten([[1, 2], [3], []]) == [1, 2, 3]
    counter = basics.Counter()
    assert counter.add() == 1
    assert counter.add(5) == 6


def test_image_path_dataset_contract(oop_dataset, tmp_path: Path) -> None:
    files = []
    for name in ("cat_1.png", "cat_2.png", "dog_1.png"):
        path = tmp_path / name.split("_")[0] / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
        files.append(path)

    dataset = oop_dataset.ImagePathDataset(files)
    assert len(dataset) == 3
    assert dataset[0] == files[0]
    assert dataset[-1] == files[-1]
    assert dataset.class_counts() == {"cat": 2, "dog": 1}
    with pytest.raises(IndexError):
        _ = dataset[3]
    with pytest.raises(TypeError):
        _ = dataset["0"]


def test_image_path_dataset_labels_and_transform(oop_dataset, tmp_path: Path) -> None:
    paths = [tmp_path / "a.png", tmp_path / "b.png"]
    with pytest.raises(ValueError):
        oop_dataset.ImagePathDataset(paths, labels=[1])
    dataset = oop_dataset.ImagePathDataset(paths, labels=[0, 1], transform=lambda p: p.name)
    assert dataset[1] == "b.png"


def test_benchmark_matches_and_times_both_paths(numpy_pandas) -> None:
    values = list(range(20))
    expected = [value * 2 + 1 for value in values]
    assert numpy_pandas.loop_scale(values) == expected
    assert numpy_pandas.vectorised_scale(np.asarray(values)).tolist() == expected

    result = numpy_pandas.benchmark(size=20_000, repeats=1)
    assert result["loop_seconds"] > 0
    assert result["numpy_seconds"] > 0
    assert result["speedup"] > 0


def test_metadata_and_groupby(numpy_pandas, tmp_path: Path) -> None:
    root = tmp_path / "data"
    make_synthetic_imagefolder(root, classes=("cat", "dog"), per_class=3, size=32, seed=5)
    frame = numpy_pandas.build_metadata(root)
    assert list(frame.columns) == ["file", "label", "width", "height", "brightness"]
    assert len(frame) == 6
    assert set(frame["label"]) == {"cat", "dog"}
    assert (frame["width"] == 32).all()
    assert frame["brightness"].between(0, 255).all()

    summary = numpy_pandas.label_summary(frame)
    assert set(summary.columns) == {
        "label",
        "images",
        "mean_width",
        "mean_height",
        "mean_brightness",
    }
    assert summary["images"].sum() == 6


def test_plot_benchmark_writes_file(numpy_pandas, tmp_path: Path) -> None:
    out = tmp_path / "figures" / "benchmark.png"
    written = numpy_pandas.plot_benchmark(
        {"loop_seconds": 0.2, "numpy_seconds": 0.01, "speedup": 20.0}, out
    )
    assert written == out
    assert out.stat().st_size > 1000
