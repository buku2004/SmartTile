from __future__ import annotations

import torch.nn as nn
from torchvision import models

SUPPORTED_MODELS = ("efficientnet_b0", "mobilenet_v3_small")


def create_model(name: str, num_classes: int, pretrained: bool = True):
    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}. Choose from {SUPPORTED_MODELS}.")
    return model


def get_gradcam_layer(model, model_name: str):
    if model_name in SUPPORTED_MODELS:
        return model.features[-1]
    raise ValueError(f"Grad-CAM layer is not configured for {model_name}.")
