from pathlib import Path

import pytest

from app.config import Settings


def test_settings_defaults() -> None:
    settings = Settings.from_env(model_dir="outputs/smoke_model")
    assert settings.model_dir == Path("outputs/smoke_model").resolve()
    assert settings.confidence_threshold == pytest.approx(0.6)
    assert settings.max_upload_bytes == 5 * 1024 * 1024


def test_model_dir_environment_override(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "chosen"))
    settings = Settings.from_env()
    assert settings.model_dir == (tmp_path / "chosen").resolve()


def test_model_path_alias(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MODEL_DIR", raising=False)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "alias"))
    settings = Settings.from_env()
    assert settings.model_dir == (tmp_path / "alias").resolve()


def test_explicit_model_dir_wins(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "env"))
    settings = Settings.from_env(model_dir=tmp_path / "explicit")
    assert settings.model_dir == (tmp_path / "explicit").resolve()


def test_threshold_and_limit_are_validated(monkeypatch) -> None:
    with pytest.raises(ValueError):
        Settings.from_env(confidence_threshold=1.5)
    monkeypatch.setenv("MAX_UPLOAD_MB", "-1")
    with pytest.raises(ValueError):
        Settings.from_env()
    monkeypatch.setenv("MAX_UPLOAD_MB", "not-a-number")
    settings = Settings.from_env(confidence_threshold=0.7)
    assert settings.max_upload_mb == 5.0
    assert settings.confidence_threshold == pytest.approx(0.7)


def test_api_version_environment(monkeypatch) -> None:
    monkeypatch.setenv("API_VERSION", "2.3.4")
    settings = Settings.from_env(model_dir="outputs/model")
    assert settings.api_version == "2.3.4"
