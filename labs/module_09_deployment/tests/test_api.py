import time

import pytest

from app.main import create_app


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test-1.0"
    assert body["classes"] == ["cat", "dog"]
    assert body["uptime_seconds"] >= 0


def test_docs_and_upload_page(client) -> None:
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert "Image classifier" in page.text


def test_model_info(client) -> None:
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["architecture"] == "small_cnn"
    assert body["image_size"] == 64
    assert body["classes"] == ["cat", "dog"]
    assert len(body["checkpoint_sha256"]) == 64
    assert len(body["meta_sha256"]) == 64


def test_predict_valid_png(client, png_bytes: bytes) -> None:
    response = client.post("/predict", files={"file": ("image.png", png_bytes, "image/png")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["label"] in {"cat", "dog", "uncertain"}
    assert body["top_label"] in {"cat", "dog"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 1e-4
    assert body["model_version"] == "test-1.0"
    assert body["threshold"] == pytest.approx(0.6)
    assert float(response.headers["X-Process-Time-Ms"]) >= 0.0


def test_predict_valid_jpeg(client, jpeg_bytes: bytes) -> None:
    response = client.post("/predict", files={"file": ("image.jpg", jpeg_bytes, "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["top_label"] in {"cat", "dog"}


def test_text_file_is_rejected_with_415(client) -> None:
    response = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    assert "JPEG or PNG" in response.json()["detail"]


def test_oversize_upload_is_rejected_with_413(client) -> None:
    oversize = b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024)
    response = client.post("/predict", files={"file": ("big.png", oversize, "image/png")})
    assert response.status_code == 413
    assert "limit" in response.json()["detail"].lower()


def test_corrupt_image_is_rejected_with_400(client) -> None:
    response = client.post(
        "/predict", files={"file": ("broken.png", b"not really a png", "image/png")}
    )
    assert response.status_code == 400
    assert "decode" in response.json()["detail"].lower()


def test_grayscale_png_is_accepted(client, grayscale_png_bytes: bytes) -> None:
    response = client.post(
        "/predict", files={"file": ("gray.png", grayscale_png_bytes, "image/png")}
    )
    assert response.status_code == 200
    assert response.json()["top_label"] in {"cat", "dog"}


def test_transparent_png_is_accepted(client, transparent_png_bytes: bytes) -> None:
    response = client.post(
        "/predict", files={"file": ("alpha.png", transparent_png_bytes, "image/png")}
    )
    assert response.status_code == 200
    assert response.json()["top_label"] in {"cat", "dog"}


def test_batch_predict(client, png_bytes: bytes, jpeg_bytes: bytes) -> None:
    files = [
        ("files", ("a.png", png_bytes, "image/png")),
        ("files", ("b.jpg", jpeg_bytes, "image/jpeg")),
    ]
    response = client.post("/predict-batch", files=files)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["total_latency_ms"] >= 0.0


def test_batch_limit_is_enforced(client, png_bytes: bytes) -> None:
    files = [("files", (f"{index}.png", png_bytes, "image/png")) for index in range(9)]
    response = client.post("/predict-batch", files=files)
    assert response.status_code == 400
    assert "At most 8" in response.json()["detail"]


def test_low_confidence_returns_uncertain(model_dir) -> None:
    import io

    from fastapi.testclient import TestClient
    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=64, class_index=0, seed=9)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    app = create_app(model_dir=model_dir, confidence_threshold=1.0)
    with TestClient(app) as client:
        response = client.post(
            "/predict", files={"file": ("image.png", buffer.getvalue(), "image/png")}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["uncertain"] is True
    assert body["label"] == "uncertain"
    assert body["top_label"] in {"cat", "dog"}


def test_unknown_route_is_404(client) -> None:
    assert client.get("/missing").status_code == 404


def test_latency_is_reasonable(client, png_bytes: bytes) -> None:
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        response = client.post("/predict", files={"file": ("image.png", png_bytes, "image/png")})
        timings.append(time.perf_counter() - started)
        assert response.status_code == 200
    assert max(timings) < 2.0
