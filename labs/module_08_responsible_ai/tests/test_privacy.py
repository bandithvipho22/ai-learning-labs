from pathlib import Path

import pytest
from PIL import Image

from rai.privacy import metadata_report, render_privacy_report, strip_directory, strip_exif


def _photo_with_gps(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (96, 72), (30, 140, 90))
    exif = Image.Exif()
    exif[0x010F] = "TestCam"
    exif[0x0110] = "TestCam 2"
    exif[0x0132] = "2026:12:01 10:00:00"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = 51.5
    gps[3] = "W"
    gps[4] = 0.1278
    image.save(path, exif=exif, quality=92)
    return path


def test_metadata_report_finds_gps(tmp_path: Path) -> None:
    source = _photo_with_gps(tmp_path / "photo.jpg")
    report = metadata_report(source)
    assert report["has_gps"] is True
    assert report["gps"]["latitude"] == pytest.approx(51.5)
    assert report["gps"]["longitude"] == pytest.approx(-0.1278)
    assert report["exif_tags"]["Make"] == "TestCam"


def test_strip_exif_removes_gps_and_camera_fields(tmp_path: Path) -> None:
    source = _photo_with_gps(tmp_path / "photo.jpg")
    destination = tmp_path / "clean" / "photo.jpg"
    result = strip_exif(source, destination)

    assert destination.exists()
    assert result["verified"] is True
    assert result["before"]["has_gps"] is True
    assert result["after"]["has_gps"] is False
    assert result["after"]["has_exif"] is False
    assert result["gps_before"]["latitude"] == pytest.approx(51.5)
    assert result["gps_after"] is None
    assert any(tag.startswith("GPS") for tag in result["removed_tags"])

    cleaned = metadata_report(destination)
    assert cleaned["has_gps"] is False
    assert cleaned["exif_tags"] == {}
    with Image.open(destination) as image:
        assert image.size == (96, 72)
        assert image.format == "JPEG"

    markdown = render_privacy_report([result])
    assert "GPS before" in markdown
    assert "yes" in markdown
    assert "Verified" in markdown


def test_strip_refuses_to_overwrite_original(tmp_path: Path) -> None:
    source = _photo_with_gps(tmp_path / "photo.jpg")
    with pytest.raises(ValueError, match="overwrite"):
        strip_exif(source, source)


def test_strip_directory_preserves_layout_and_copies_other_files(tmp_path: Path) -> None:
    source = _photo_with_gps(tmp_path / "in" / "nested" / "photo.jpg")
    (source.parent / "notes.txt").write_text("keep me", encoding="utf-8")
    reports = strip_directory(tmp_path / "in", tmp_path / "out")
    assert len(reports) == 1
    assert (tmp_path / "out" / "nested" / "photo.jpg").exists()
    assert (tmp_path / "out" / "nested" / "notes.txt").read_text(encoding="utf-8") == "keep me"
    assert metadata_report(tmp_path / "out" / "nested" / "photo.jpg")["has_exif"] is False
