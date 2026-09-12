"""Deep classical feature extraction backbones.

Projects high-dimensional MRI image pixels down to an n_qubit dimensional
continuous latent representation θ ∈ [-π, π]^n for quantum embedding.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CustomConvBackbone(nn.Module):
    """Lightweight 4-stage convolutional feature extractor designed for medical MRI."""

    def __init__(self, in_channels: int = 1, latent_dim: int = 4, dropout: float = 0.2):
        super().__init__()
        self.latent_dim = latent_dim

        self.features = nn.Sequential(
            # Stage 1: 128x128 -> 64x64
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Stage 2: 64x64 -> 32x32
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Stage 3: 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Stage 4: Global pooling
            nn.AdaptiveAvgPool2d((2, 2)),
        )

        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64 * 2 * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, latent_dim),
            nn.Tanh(),  # Constrain outputs to [-1, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        latent = self.bottleneck(feat)
        # Rescale [-1, 1] to [-π, π] for quantum gate rotations
        return latent * torch.pi


class ResNetBackbone(nn.Module):
    """ResNet-18 backbone adapted for single or multi-channel MRI images."""

    def __init__(self, in_channels: int = 1, latent_dim: int = 4, pretrained: bool = False):
        super().__init__()
        self.latent_dim = latent_dim

        # Load weights or init scratch
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        base = models.resnet18(weights=weights)

        # Adapt first conv layer if input is grayscale (1 channel)
        if in_channels != 3:
            original_conv = base.conv1
            base.conv1 = nn.Conv2d(
                in_channels,
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias,
            )

        # Replace classification fc with quantum bottleneck projection
        num_features = base.fc.in_features
        base.fc = nn.Sequential(
            nn.Linear(num_features, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, latent_dim),
            nn.Tanh(),
        )
        self.model = base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.model(x)
        # Rescale [-1, 1] to [-π, π]
        return latent * torch.pi


def get_backbone(
    name: str = "custom_conv",
    in_channels: int = 1,
    latent_dim: int = 4,
    pretrained: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Factory function returning the specified classical backbone."""
    name = name.lower()
    if name in ("custom_conv", "custom", "convnet"):
        return CustomConvBackbone(in_channels=in_channels, latent_dim=latent_dim, dropout=dropout)
    elif name in ("resnet", "resnet18"):
        return ResNetBackbone(in_channels=in_channels, latent_dim=latent_dim, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown backbone: '{name}'. Choose 'custom_conv' or 'resnet18'.")
