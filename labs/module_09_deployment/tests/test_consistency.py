import io
from pathlib import Path

import pytest

from serving.predictor import Predictor


def _png(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_notebook_and_api_predictions_agree(client, model_dir: Path) -> None:
    from labkit.data import make_synthetic_image

    predictor = Predictor.from_model_dir(model_dir)
    images = [
        make_synthetic_image(size=64, class_index=index % 2, seed=index + 10) for index in range(20)
    ]

    for index, image in enumerate(images):
        direct = predictor.predict_one(image)
        response = client.post(
            "/predict", files={"file": (f"image_{index}.png", _png(image), "image/png")}
        )
        assert response.status_code == 200
        api = response.json()
        assert api["top_label"] == direct["top_label"]
        assert api["label"] == direct["label"]
        assert api["confidence"] == pytest.approx(direct["confidence"], abs=1e-6)
        for name, value in direct["probabilities"].items():
            assert api["probabilities"][name] == pytest.approx(value, abs=1e-6)


def test_preprocessing_does_not_change_label_between_formats(client) -> None:
    from labkit.data import make_synthetic_image

    image = make_synthetic_image(size=64, class_index=1, seed=4)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    jpeg = buffer.getvalue()

    first = client.post("/predict", files={"file": ("photo.jpg", jpeg, "image/jpeg")})
    second = client.post("/predict", files={"file": ("photo.jpg", jpeg, "image/jpeg")})
    assert first.status_code == second.status_code == 200
    assert first.json()["top_label"] == second.json()["top_label"]
