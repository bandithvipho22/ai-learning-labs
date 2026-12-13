import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from serving.loading import SmallCNN, default_meta, save_model  # noqa: E402


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write a tiny synthetic checkpoint once per test session."""
    import torch

    folder = tmp_path_factory.mktemp("model")
    torch.manual_seed(7)
    model = SmallCNN(num_classes=2).eval()
    meta = default_meta(
        classes=["cat", "dog"],
        image_size=64,
        architecture="small_cnn",
        version="test-1.0",
        model_name="Test classifier",
        training_date="2026-01-01",
    )
    save_model(model, folder, meta)
    return folder


@pytest.fixture
def client(model_dir: Path):
    """Return a TestClient with the lifespan running."""
    from app.main import create_app
    from fastapi.testclient import TestClient

    with TestClient(create_app(model_dir=model_dir)) as test_client:
        yield test_client


def _encode(image, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    """A deterministic RGB PNG."""
    from labkit.data import make_synthetic_image

    return _encode(make_synthetic_image(size=96, class_index=1, seed=5))


@pytest.fixture
def jpeg_bytes() -> bytes:
    """A deterministic JPEG."""
    from labkit.data import make_synthetic_image

    return _encode(make_synthetic_image(size=80, class_index=0, seed=6), "JPEG")


@pytest.fixture
def grayscale_png_bytes() -> bytes:
    """An 8-bit grayscale PNG."""
    from PIL import Image

    image = Image.new("L", (64, 64), 128)
    for x in range(0, 64, 8):
        for y in range(64):
            image.putpixel((x, y), 255)
    return _encode(image)


@pytest.fixture
def transparent_png_bytes() -> bytes:
    """An RGBA PNG with a transparent border and an opaque centre."""
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((14, 14, 50, 50), fill=(220, 60, 60, 255))
    return _encode(image)
