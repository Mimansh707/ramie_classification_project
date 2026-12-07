"""Model factory for the architectures compared in this study."""

from __future__ import annotations

import timm
import torch.nn as nn
from torchvision import models as tvm

# Per-architecture optimizer defaults. Pretrained backbones are fully fine-tuned
# with smaller learning rates; the baseline CNN is trained from scratch.
MODEL_DEFAULTS: dict[str, dict[str, float]] = {
    "cnn": {"lr": 1e-3, "weight_decay": 1e-4},
    "mobilenet_v2": {"lr": 3e-4, "weight_decay": 1e-4},
    "resnet50": {"lr": 1e-4, "weight_decay": 1e-4},
    "vit_s16": {"lr": 5e-5, "weight_decay": 5e-2},
}


class BaselineCNN(nn.Module):
    """VGG-style network with four double-convolution stages.

    Serves as a from-scratch reference point for measuring the contribution of
    ImageNet pretraining.
    """

    def __init__(
        self,
        num_classes: int,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        stages, in_ch = [], 3
        for width in widths:
            stages += [
                nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = width
        self.features = nn.Sequential(*stages)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(in_ch, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int) -> nn.Module:
    """Build an architecture with a new ``num_classes`` head; backbones load ImageNet weights."""
    if name == "cnn":
        return BaselineCNN(num_classes)
    if name == "mobilenet_v2":
        model = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V2)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model
    if name == "resnet50":
        model = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if name == "vit_s16":
        return timm.create_model("vit_small_patch16_224", pretrained=True, num_classes=num_classes)
    raise ValueError(f"Unknown architecture: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
