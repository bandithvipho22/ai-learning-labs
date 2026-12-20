"""Grad-CAM focus-box localization for classifier checkpoints."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

FOCUS_THRESHOLD = 0.45
FOCUS_PADDING = 0.02


def _last_conv_layer(model: nn.Module) -> nn.Conv2d:
    """Return the final convolutional layer used for Grad-CAM."""
    conv_layers = [module for module in model.modules() if isinstance(module, nn.Conv2d)]
    if not conv_layers:
        raise ValueError("Model has no Conv2d layers for Grad-CAM.")
    return conv_layers[-1]


def _center_crop_mapping(
    width: int,
    height: int,
    input_size: int,
) -> tuple[int, int, float, float]:
    """Map the evaluation Resize + CenterCrop back to the original image."""
    if width >= height:
        resized_width = int(width * input_size / height)
        resized_height = input_size
    else:
        resized_width = input_size
        resized_height = int(height * input_size / width)
    crop_left = (resized_width - input_size) // 2
    crop_top = (resized_height - input_size) // 2
    return resized_width, resized_height, float(crop_left), float(crop_top)


def _box_from_heatmap(
    cam: torch.Tensor,
    original_size: tuple[int, int],
    input_size: int,
    threshold: float = FOCUS_THRESHOLD,
) -> dict[str, float]:
    """Turn a normalized crop heatmap into a padded box in original coordinates."""
    mask = cam >= threshold
    if not bool(mask.any()):
        return {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}

    original_width, original_height = original_size
    resized_width, resized_height, crop_left, crop_top = _center_crop_mapping(
        original_width,
        original_height,
        input_size,
    )
    ys, xs = torch.where(mask)
    x1 = (float(xs.min().item()) + crop_left) / resized_width
    y1 = (float(ys.min().item()) + crop_top) / resized_height
    x2 = (float(xs.max().item() + 1) + crop_left) / resized_width
    y2 = (float(ys.max().item() + 1) + crop_top) / resized_height

    # The crop covers the center of the image; keep the box inside the crop region.
    x1 = max(crop_left / resized_width, x1 - FOCUS_PADDING)
    y1 = max(crop_top / resized_height, y1 - FOCUS_PADDING)
    x2 = min((crop_left + input_size) / resized_width, x2 + FOCUS_PADDING)
    y2 = min((crop_top + input_size) / resized_height, y2 + FOCUS_PADDING)
    if x2 <= x1 or y2 <= y1:
        return {"x1": 0.0, "y1": 0.0, "x2": 1.0, "y2": 1.0}
    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}


class GradCAM:
    """Compute a Grad-CAM heatmap box for a classifier's top prediction."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.layer = _last_conv_layer(model)

    def analyze(
        self,
        tensor: torch.Tensor,
        image_size: tuple[int, int],
        input_size: int,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Return top-class probabilities and a normalized focus box."""
        activation: torch.Tensor | None = None

        def capture(_module: nn.Module, _inputs: object, output: torch.Tensor) -> None:
            nonlocal activation
            activation = output

        handle = self.layer.register_forward_hook(capture)
        try:
            tensor = tensor.detach().requires_grad_(True)
            logits = self.model(tensor)
            probabilities = torch.softmax(logits.float(), dim=1).detach().cpu().squeeze(0)
            index = int(torch.argmax(probabilities))
            if activation is None:
                raise RuntimeError("Grad-CAM did not capture an activation.")
            gradients = torch.autograd.grad(logits[0, index], activation)[0]
        finally:
            handle.remove()

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True)).detach().cpu()
        cam = (
            F.interpolate(
                cam,
                size=(input_size, input_size),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze(0)
            .squeeze(0)
        )
        cam_min = cam.min()
        cam_max = cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
        return probabilities, _box_from_heatmap(cam, image_size, input_size)
