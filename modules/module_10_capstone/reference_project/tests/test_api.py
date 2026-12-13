"""API tests with a tiny synthetic checkpoint: no downloads, no real training."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import torch
from app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image
from src.models import SmallCNN


def _png_bytes(color: tuple[int, int, int] = (32, 78, 121), size: int = 48) -> bytes:
    """Return a valid in-memory PNG image."""
    buffer = io.BytesIO()
    Image.new("RGB", (size, size), color).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Create an app backed by a tiny, randomly initialised checkpoint."""
    model = SmallCNN(num_classes=2, dropout=0.0)
    checkpoint = tmp_path / "tiny.pt"
    torch.save({"state_dict": model.state_dict()}, checkpoint)

    meta = {
        "model_name": "smallcnn",
        "classes": ["cat", "dog"],
        "image_size": 32,
        "normalization": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "created_utc": "2026-01-01T00:00:00Z",
        "parameter_count": 300_000,
    }
    meta_path = tmp_path / "model_meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    app = create_app(checkpoint_path=checkpoint, meta_path=meta_path)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["classes"] == ["cat", "dog"]


def test_model_info(client: TestClient) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["image_size"] == 32


def test_predict_valid_image(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("cat.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"cat", "dog"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == {"cat", "dog"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["model_version"] == "2026-01-01T00:00:00Z"


def test_predict_rejects_wrong_content_type(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_predict_rejects_corrupt_image(client: TestClient) -> None:
    response = client.post(
        "/predict",
        files={"file": ("broken.png", b"this is not an image", "image/png")},
    )
    assert response.status_code == 400


def test_predict_rejects_empty_file(client: TestClient) -> None:
    response = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert response.status_code == 400


def test_predict_requires_a_file(client: TestClient) -> None:
    assert client.post("/predict").status_code == 422


def test_root_points_to_docs(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"
