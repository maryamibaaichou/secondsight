"""MobileNetV3-Small with three independent quality scores."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from secondsight.labels import LABELS
from secondsight.preprocess import IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE


def build_model(pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, len(LABELS))
    return model


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def lock_frozen_batchnorm(model: nn.Module) -> int:
    """Keep frozen BatchNorm statistics fixed.

    ``requires_grad = False`` does not stop a BatchNorm layer from updating
    its running mean and variance while the module is in train mode. Call
    this after freezing, and again after ``model.train()``, so a frozen
    block keeps the statistics it had when it was locked.
    """
    locked = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and not any(
            parameter.requires_grad for parameter in module.parameters()
        ):
            module.eval()
            locked += 1
    return locked


def unfreeze_last_blocks(model: nn.Module, blocks: int = 4) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    start = max(0, len(model.features) - blocks)
    for module in list(model.features.children())[start:]:
        for parameter in module.parameters():
            parameter.requires_grad = True
    for parameter in model.classifier.parameters():
        parameter.requires_grad = True


def trainable_parameters(model: nn.Module):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def save_checkpoint(path: Path, model: nn.Module, thresholds: dict[str, float], stage: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": list(LABELS),
            "thresholds": thresholds,
            "stage": stage,
            "input_size": INPUT_SIZE,
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
