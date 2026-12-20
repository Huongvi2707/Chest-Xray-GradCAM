"""ResNet18 classifier for NORMAL (0) and PNEUMONIA (1)."""

from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.resnet import ResNet

CLASS_NAMES = ("NORMAL", "PNEUMONIA")
BACKBONE_STAGES = ("layer1", "layer2", "layer3", "layer4")


def configure_trainable_layers(model: ResNet, trainable_stages: int = 0) -> None:
    """Train the head and optionally the last 1–4 residual stages."""
    if not 0 <= trainable_stages <= len(BACKBONE_STAGES):
        raise ValueError("trainable_stages must be between 0 and 4")

    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    for stage in BACKBONE_STAGES[len(BACKBONE_STAGES) - trainable_stages:]:
        getattr(model, stage).requires_grad_(True)

    if model.training:
        set_training_mode(model)


def set_training_mode(model: ResNet) -> None:
    """Enter training mode while keeping frozen BatchNorm statistics fixed."""
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d) and not layer.weight.requires_grad:
            layer.eval()


def build_resnet18(
    weights: ResNet18_Weights | None = None,
    trainable_stages: int = 0,
) -> ResNet:
    """Build a two-logit classifier, loading selected weights only from local cache."""
    checkpoint = None
    if weights is not None:
        filename = Path(urlparse(weights.url).path).name
        checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Pretrained weights are missing from local cache: {checkpoint}")

    model = resnet18(weights=None)
    if checkpoint is not None:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)

    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    configure_trainable_layers(model, trainable_stages)
    return model


def gradcam_target_layer(model: ResNet) -> nn.Conv2d:
    """Return the last convolution before pooling and classification."""
    return model.layer4[-1].conv2
