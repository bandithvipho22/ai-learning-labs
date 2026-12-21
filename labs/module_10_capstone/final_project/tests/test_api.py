"""API tests with a temporary checkpoint and a real test photo."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from src.models import SmallCNN
from src.utils import project_path

from app.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Create an app backed by a temporary, randomly initialised checkpoint."""
    model = SmallCNN(num_classes=2)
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


def _real_photo(tmp_path: Path) -> Path:
    """Return one real test photo, or a generated fallback JPEG when data/pets_mini is absent."""
    folder = project_path("data", "pets_mini", "test", "cat")
    if folder.is_dir():
        photos = sorted(path for path in folder.iterdir() if path.is_file())
        if photos:
            return photos[0]
    fallback = tmp_path / "cat_sample.jpg"
    Image.new("RGB", (64, 64), color=(160, 120, 90)).save(fallback, format="JPEG")
    return fallback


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


def test_predict_valid_image(client: TestClient, tmp_path: Path) -> None:
    photo = _real_photo(tmp_path)
    response = client.post(
        "/predict",
        files={"file": (photo.name, photo.read_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"cat", "dog"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == {"cat", "dog"}
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-5)
    assert body["localization_method"] in {"ssdlite-coco", "grad-cam"}
    bbox = body["bbox"]
    assert set(bbox) == {"x1", "y1", "x2", "y2"}
    assert 0.0 <= bbox["x1"] < bbox["x2"] <= 1.0
    assert 0.0 <= bbox["y1"] < bbox["y2"] <= 1.0
    if body["localization_method"] == "ssdlite-coco":
        assert body["detected_label"] == "cat"
        assert 0.0 <= body["detection_confidence"] <= 1.0
    else:
        assert body["detected_label"] is None
        assert body["detection_confidence"] is None
    assert body["model_version"] == "2026-01-01T00:00:00Z"


def test_predict_applies_exif_orientation(client: TestClient, tmp_path: Path) -> None:
    photo = _real_photo(tmp_path)
    baseline = client.post(
        "/predict",
        files={"file": (photo.name, photo.read_bytes(), "image/jpeg")},
    ).json()

    with Image.open(photo) as image:
        # Store pixels rotated 90 degrees clockwise and tag Orientation=8 (rotate 90 CCW to display).
        rotated = image.rotate(-90, expand=True)
        exif = image.getexif()
        exif[274] = 8
        buf = BytesIO()
        rotated.save(buf, format="JPEG", exif=exif.tobytes())

    transposed = client.post(
        "/predict",
        files={"file": ("rotated.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert transposed.status_code == 200
    body = transposed.json()
    assert body["bbox"] == pytest.approx(baseline["bbox"], abs=0.05)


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
    body = response.json()
    assert body["docs"] == "/docs"
    assert body["demo"] == "/demo"


def test_demo_page(client: TestClient) -> None:
    response = client.get("/demo")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Pet Species Classifier" in response.text
    assert "/predict" in response.text
    assert 'id="bbox"' in response.text


def test_demo_page_uses_static_assets(client: TestClient) -> None:
    page = client.get("/demo")
    assert "/static/styles.css" in page.text
    assert "/static/app.js" in page.text
    assert "<style" not in page.text.lower()

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert "text/css" in styles.headers["content-type"]

    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
