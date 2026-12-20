from pathlib import Path

import pandas as pd
import pytest
from PIL import Image, ImageEnhance

from rai.leakage import (
    create_leaky_demo,
    find_duplicate_hashes,
    find_filename_label_leakage,
    find_near_duplicates,
    find_shared_groups,
    leakage_audit,
    run_leakage_ab,
    scan_split_files,
)


def _save(path: Path, colour: tuple[int, int, int], seed: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (48, 48), colour)
    for x in range(48):
        for y in range(48):
            if (x + y + seed) % 7 == 0:
                image.putpixel((x, y), (255, 255, 255))
    image.save(path)


def _build_dataset(root: Path) -> Path:
    _save(root / "train" / "cat" / "cat_0001.png", (200, 40, 40), seed=1)
    # Exact duplicate across train and test.
    _save(root / "test" / "cat" / "copy_of_train.png", (200, 40, 40), seed=1)
    _save(root / "train" / "dog" / "dog_0007.png", (30, 120, 200), seed=2)
    # Near duplicate: same picture, slightly brighter, in validation.
    source = Image.open(root / "train" / "dog" / "dog_0007.png")
    brighter = ImageEnhance.Brightness(source).enhance(1.08)
    (root / "val" / "dog").mkdir(parents=True, exist_ok=True)
    brighter.save(root / "val" / "dog" / "bright_variant.png")
    return root


def test_planted_duplicate_and_group_and_name_leaks_are_detected(tmp_path: Path) -> None:
    root = _build_dataset(tmp_path / "data")
    records = scan_split_files(root)
    duplicates = find_duplicate_hashes(records)
    near = find_near_duplicates(records, max_distance=8)
    names = find_filename_label_leakage(records)

    assert len(duplicates) == 1
    assert duplicates[0]["splits"] == ["test", "train"]
    assert any(pair["distance"] <= 8 for pair in near)
    assert any(item["relative_path"].endswith("dog_0007.png") for item in names)
    assert any(item["relative_path"].endswith("cat_0001.png") for item in names)

    metadata = pd.DataFrame(
        {
            "image_id": ["a", "b", "c"],
            "split": ["train", "test", "train"],
            "group": ["person-1", "person-1", "person-2"],
        }
    )
    shared = find_shared_groups(metadata)
    assert shared == [{"group": "person-1", "splits": ["test", "train"], "count": 2}]


def test_demo_has_multiple_planted_findings(tmp_path: Path) -> None:
    created = create_leaky_demo(tmp_path / "demo")
    audit = leakage_audit(created["root"], metadata=created["meta_path"])

    assert audit["has_findings"]
    assert len(audit["duplicates"]) >= 8
    assert len(audit["shared_groups"]) >= 8
    assert len(audit["filename_leaks"]) >= 8
    assert audit["n_images"] == sum(created["counts"].values())


def test_leaky_split_scores_higher_than_group_split() -> None:
    result = run_leakage_ab(n_per_class=14, seed=0)
    assert result["leaky"]["accuracy"] > result["clean"]["accuracy"]
    assert result["inflation"] > 0.10
    assert result["leaky"]["groups_shared_between_splits"] > 0
    assert result["clean"]["groups_shared_between_splits"] == 0


def test_missing_dataset_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        scan_split_files(tmp_path / "nope")
