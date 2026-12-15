"""Deep learning classifier architecture."""

from typing import Any

import torch
from torch import nn
from torchvision import models

from src.data.classes import NUM_CLASSES


class SimpleCNN(nn.Module):
    """Compact CNN trained from scratch on 64x64 RGB images."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_model(config: dict[str, Any]) -> nn.Module:
    """Build the classifier network."""
    dl_cfg = config.get("dl", config)
    arch = dl_cfg.get("arch", "resnet18")
    dropout = float(dl_cfg.get("dropout", 0.2))
    pretrained = bool(dl_cfg.get("pretrained", True))
    freeze_backbone = bool(dl_cfg.get("freeze_backbone", False))

    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, NUM_CLASSES),
        )
        return model

    if arch == "simple_cnn":
        return SimpleCNN(num_classes=NUM_CLASSES, dropout=dropout)

    raise ValueError(f"Unsupported DL architecture: {arch}")
