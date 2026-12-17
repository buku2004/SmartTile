from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray
from PIL import Image

from .model import get_gradcam_layer


def make_gradcam(
    model: nn.Module,
    model_name: str,
    image_tensor: torch.Tensor,
    class_index: int,
) -> NDArray[np.float32]:
    """Return a 0..1 Grad-CAM map. image_tensor must have shape [1, 3, H, W]."""
    if image_tensor.ndim != 4 or image_tensor.shape[0] != 1 or image_tensor.shape[1] != 3:
        raise ValueError("Grad-CAM expects one image with shape [1, 3, H, W].")
    if image_tensor.shape[2] == 0 or image_tensor.shape[3] == 0:
        raise ValueError("Grad-CAM expects an image with non-empty spatial dimensions.")

    activations: list[torch.Tensor] = []
    target_layer = get_gradcam_layer(model, model_name)

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    forward_handle = target_layer.register_forward_hook(forward_hook)
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode(False), torch.enable_grad():
            input_with_grad = image_tensor.detach().clone().requires_grad_(True)
            logits = model(input_with_grad)
            if logits.ndim != 2 or logits.shape[0] != 1:
                raise RuntimeError("Grad-CAM expects model output with shape [1, number_of_classes].")
            if not 0 <= class_index < logits.shape[1]:
                raise ValueError(f"Class index {class_index} is outside the model output range.")
            if not activations:
                raise RuntimeError("Grad-CAM hook did not capture the target-layer activations.")
            activation = activations[0]
            gradient = torch.autograd.grad(logits[0, class_index], activation)[0]
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activation).sum(dim=1, keepdim=True).relu()
        cam = torch.nn.functional.interpolate(
            cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()
        return cam
    finally:
        forward_handle.remove()
        model.train(was_training)


def overlay_gradcam(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.38) -> Image.Image:
    if heatmap.ndim != 2 or heatmap.size == 0:
        raise ValueError("Grad-CAM heatmap must be a non-empty 2D array.")
    if not np.isfinite(heatmap).all():
        raise ValueError("Grad-CAM heatmap must contain only finite values.")
    if not 0 <= alpha <= 1:
        raise ValueError("Overlay alpha must be between 0 and 1.")

    image = image.convert("RGB")
    heatmap_img = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(image.size)
    heat = np.asarray(heatmap_img, dtype=np.float32) / 255.0
    colored = np.stack(
        (
            np.clip(1.5 * heat, 0, 1),
            np.clip(1.5 - np.abs(2 * heat - 1) * 1.5, 0, 1),
            np.clip(1 - 1.5 * heat, 0, 1),
        ),
        axis=-1,
    )
    base = np.asarray(image, dtype=np.float32) / 255.0
    activation_alpha = (alpha * heat)[..., np.newaxis]
    blended = np.clip((1 - activation_alpha) * base + activation_alpha * colored, 0, 1)
    return Image.fromarray(np.uint8(blended * 255))
