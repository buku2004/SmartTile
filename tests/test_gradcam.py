import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from src.gradcam import make_gradcam, overlay_gradcam


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 4, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(4, 2)

    def forward(self, image):
        features = self.features(image)
        return self.classifier(features.mean(dim=(2, 3)))


def test_gradcam_runs_inside_no_grad_and_restores_training_mode():
    model = TinyClassifier().train()
    image = torch.rand(1, 3, 32, 32)

    with torch.no_grad():
        heatmap = make_gradcam(model, "efficientnet_b0", image, class_index=1)

    assert heatmap.shape == (32, 32)
    assert heatmap.dtype == np.float32
    assert np.isfinite(heatmap).all()
    assert 0 <= heatmap.min() <= heatmap.max() <= 1
    assert model.training


def test_gradcam_runs_inside_inference_mode():
    model = TinyClassifier().eval()

    with torch.inference_mode():
        heatmap = make_gradcam(
            model, "efficientnet_b0", torch.rand(1, 3, 32, 32), class_index=1
        )

    assert heatmap.shape == (32, 32)
    assert np.isfinite(heatmap).all()


def test_gradcam_works_when_model_parameters_are_frozen():
    model = TinyClassifier().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    heatmap = make_gradcam(model, "efficientnet_b0", torch.rand(1, 3, 32, 32), class_index=0)

    assert heatmap.shape == (32, 32)
    assert np.isfinite(heatmap).all()


def test_gradcam_rejects_invalid_class_and_batch_shapes():
    model = TinyClassifier().eval()
    image = torch.rand(1, 3, 32, 32)

    with pytest.raises(ValueError, match="outside the model output range"):
        make_gradcam(model, "efficientnet_b0", image, class_index=2)
    with pytest.raises(ValueError, match="one image"):
        make_gradcam(model, "efficientnet_b0", image.repeat(2, 1, 1, 1), class_index=1)


def test_overlay_uses_heatmap_and_validates_inputs():
    image = Image.new("RGB", (20, 20), color=(100, 100, 100))
    heatmap = np.zeros((4, 4), dtype=np.float32)
    heatmap[1:3, 1:3] = 1

    overlay = overlay_gradcam(image, heatmap)

    assert overlay.size == image.size
    assert np.asarray(overlay).std() > 0
    with pytest.raises(ValueError, match="2D"):
        overlay_gradcam(image, np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="alpha"):
        overlay_gradcam(image, heatmap, alpha=1.5)
