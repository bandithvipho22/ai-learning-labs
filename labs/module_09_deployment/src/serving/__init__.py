"""Load a serving checkpoint and turn images into predictions."""

from __future__ import annotations

from serving.loading import (
    REQUIRED_META_KEYS,
    SUPPORTED_ARCHITECTURES,
    SmallCNN,
    build_model,
    load_meta,
    load_model,
    save_model,
    validate_meta,
)
from serving.predictor import Predictor
from serving.preprocessing import (
    ImageDecodeError,
    ImageTooLargeError,
    build_eval_transform,
    decode_image_bytes,
    preprocess_image,
    to_rgb,
)

__all__ = [
    "REQUIRED_META_KEYS",
    "SUPPORTED_ARCHITECTURES",
    "ImageDecodeError",
    "ImageTooLargeError",
    "Predictor",
    "SmallCNN",
    "build_eval_transform",
    "build_model",
    "decode_image_bytes",
    "load_meta",
    "load_model",
    "preprocess_image",
    "save_model",
    "to_rgb",
    "validate_meta",
]

__version__ = "1.0.0"
