import io

import pytest
from PIL import Image

from serving.preprocessing import (
    ImageDecodeError,
    ImageTooLargeError,
    build_eval_transform,
    decode_image_bytes,
    to_rgb,
)


def test_eval_transform_shape_and_dtype() -> None:
    import torch

    transform = build_eval_transform(48, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    image = Image.new("RGB", (100, 80), (200, 100, 50))
    tensor = transform(image)
    assert tensor.shape == (3, 48, 48)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_grayscale_is_converted_to_rgb(grayscale_png_bytes: bytes) -> None:
    image = decode_image_bytes(grayscale_png_bytes)
    assert image.mode == "RGB"
    assert image.size == (64, 64)


def test_transparent_png_is_composited_on_white(transparent_png_bytes: bytes) -> None:
    image = decode_image_bytes(transparent_png_bytes)
    assert image.mode == "RGB"
    assert image.getpixel((0, 0)) == (255, 255, 255)
    red, green, blue = image.getpixel((32, 32))
    assert red > 150
    assert green < 140


def test_to_rgb_handles_la_mode() -> None:
    image = Image.new("LA", (16, 16), (100, 0))
    converted = to_rgb(image)
    assert converted.mode == "RGB"
    assert converted.getpixel((0, 0)) == (255, 255, 255)


def test_corrupt_and_empty_bytes_raise() -> None:
    with pytest.raises(ImageDecodeError):
        decode_image_bytes(b"")
    with pytest.raises(ImageDecodeError):
        decode_image_bytes(b"this is not an image")
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), (1, 2, 3)).save(buffer, format="PNG")
    truncated = buffer.getvalue()[:40]
    with pytest.raises(ImageDecodeError):
        decode_image_bytes(truncated)


def test_size_limit_and_tiny_image(monkeypatch) -> None:
    with pytest.raises(ImageTooLargeError):
        decode_image_bytes(b"x" * 100, max_bytes=10)
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), (0, 0, 0)).save(buffer, format="PNG")
    with pytest.raises(ImageDecodeError, match="smaller"):
        decode_image_bytes(buffer.getvalue())

    monkeypatch.setattr("serving.preprocessing.MAX_PIXELS", 16)
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (0, 0, 0)).save(buffer, format="PNG")
    with pytest.raises(ImageDecodeError, match="pixel limit"):
        decode_image_bytes(buffer.getvalue())


def test_bad_transform_arguments() -> None:
    with pytest.raises(ValueError):
        build_eval_transform(4, [0, 0, 0], [1, 1, 1])
    with pytest.raises(ValueError):
        build_eval_transform(32, [0, 0], [1, 1])
