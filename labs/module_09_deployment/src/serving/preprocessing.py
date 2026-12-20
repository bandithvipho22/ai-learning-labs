"""Decode, normalize and transform images for serving."""

from __future__ import annotations

import io
from typing import Any

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms import v2

MAX_PIXELS = 25_000_000  # Guard against decompression bombs.


class ImageDecodeError(ValueError):
    """Raised when bytes cannot be decoded into a usable image."""


class ImageTooLargeError(ValueError):
    """Raised when an upload exceeds the configured byte limit."""


def to_rgb(image: Image.Image) -> Image.Image:
    """Return an oriented RGB image with transparency flattened on white."""
    oriented = ImageOps.exif_transpose(image)
    has_alpha = oriented.mode in {"RGBA", "LA"} or (
        oriented.mode == "P" and "transparency" in oriented.info
    )
    if has_alpha:
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return oriented.convert("RGB")


def decode_image_bytes(
    data: bytes,
    max_bytes: int | None = None,
) -> Image.Image:
    """Decode bytes into an RGB image and validate its size."""
    if max_bytes is not None and len(data) > max_bytes:
        raise ImageTooLargeError(f"upload is {len(data)} bytes; limit is {max_bytes} bytes")
    if not data:
        raise ImageDecodeError("upload is empty")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            width, height = opened.size
            if width * height > MAX_PIXELS:
                raise ImageDecodeError(f"image is {width}x{height}; pixel limit is {MAX_PIXELS}")
            opened.load()
            image = to_rgb(opened)
    except ImageDecodeError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        raise ImageDecodeError(f"could not decode the image: {error}") from error
    if image.width < 8 or image.height < 8:
        raise ImageDecodeError("image is smaller than 8x8 pixels")
    return image


def build_eval_transform(
    image_size: int,
    mean: list[float] | tuple[float, ...],
    std: list[float] | tuple[float, ...],
) -> Any:
    """Build the deterministic evaluation transform."""
    if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 8:
        raise ValueError("image_size must be at least 8")
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("mean and std must have three values")
    return v2.Compose(
        [
            v2.ToImage(),
            v2.Resize((image_size, image_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def preprocess_image(
    image: Image.Image,
    meta: dict[str, Any],
    transform: Any | None = None,
) -> Any:
    """Convert one image to a batched tensor using model metadata."""
    if transform is None:
        transform = build_eval_transform(meta["image_size"], meta["mean"], meta["std"])
    return transform(to_rgb(image)).unsqueeze(0)
