"""Decode and preprocess uploaded images exactly as evaluation did.

Deployment bugs are usually preprocessing bugs: a different resize, missing
normalisation or the wrong channel order. The API and the training script both
use :func:`build_eval_transform`, so there is one definition of the contract.

Grayscale images are converted to three channels. Transparent PNGs are composited
onto white, not black, so a cut-out subject does not become a dark rectangle.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

logger = logging.getLogger(__name__)

MAX_PIXELS = 25_000_000  # about 5000 x 5000; guards against decompression bombs


class ImageDecodeError(ValueError):
    """Raised when bytes cannot be decoded into a usable image."""


class ImageTooLargeError(ValueError):
    """Raised when an upload exceeds the configured byte limit."""


def to_rgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation, flatten transparency and return an RGB image.

    Args:
        image: Any Pillow image.

    Returns:
        A new RGB image. RGBA, LA and palette images are composited over a
        white background so the result is deterministic and visible.
    """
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
    """Decode bytes into an RGB image and reject corrupt or oversized input.

    Args:
        data: Raw file bytes.
        max_bytes: Optional byte limit. The check runs before decoding.

    Returns:
        An RGB Pillow image with orientation applied.

    Raises:
        ImageTooLargeError: If ``max_bytes`` is exceeded.
        ImageDecodeError: If the bytes are empty, truncated or not an image.
    """
    if max_bytes is not None and len(data) > max_bytes:
        raise ImageTooLargeError(f"upload is {len(data)} bytes; the limit is {max_bytes} bytes")
    if not data:
        raise ImageDecodeError("upload is empty")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            if opened.width * opened.height > MAX_PIXELS:
                raise ImageDecodeError(
                    f"image is {opened.width}x{opened.height}; the pixel limit is {MAX_PIXELS}"
                )
            opened.load()
            image = to_rgb(opened)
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
    """Build the deterministic evaluation transform used by the service.

    Args:
        image_size: Target square side length.
        mean: Three normalisation means, in RGB order.
        std: Three normalisation standard deviations, in RGB order.

    Returns:
        A ``torchvision.transforms.v2.Compose`` mapping a PIL image to a
        float32 tensor of shape ``(3, image_size, image_size)``.
    """
    import torch
    from torchvision.transforms import v2

    if image_size < 8:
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


def preprocess_image(image: Image.Image, meta: dict[str, Any]) -> Any:
    """Convert one image to a batched tensor using checkpoint metadata.

    Args:
        image: Decoded RGB image.
        meta: Validated model metadata with ``image_size``, ``mean`` and
            ``std``.

    Returns:
        Tensor of shape ``(1, 3, image_size, image_size)``.
    """
    transform = build_eval_transform(meta["image_size"], meta["mean"], meta["std"])
    tensor = transform(to_rgb(image))
    return tensor.unsqueeze(0)


def load_image_file(path: str | Path) -> Image.Image:
    """Read one image from disk with the same validation as an upload."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"image not found: {source}")
    return decode_image_bytes(source.read_bytes())
