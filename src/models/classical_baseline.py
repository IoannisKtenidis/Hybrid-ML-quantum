"""Classical Baseline CNN Model.

Uses an identical backbone architecture to the Hybrid QNN, but replaces
the quantum circuit layer with a classical multi-layer perceptron (MLP)
with equivalent parameter capacity for fair benchmarking.
"""

from typing import Any

import torch
import torch.nn as nn

from .backbone import get_backbone


class ClassicalCNN(nn.Module):
    """Pure classical CNN baseline for comparative benchmarking."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        latent_dim: int = 4,
        backbone_name: str = "custom_conv",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # 1. Identical feature extraction backbone
        self.backbone = get_backbone(
            name=backbone_name,
            in_channels=in_channels,
            latent_dim=latent_dim,
            dropout=dropout,
        )

        # 2. Classical counterpart to the quantum layer
        self.dense_layer = nn.Sequential(
            nn.BatchNorm1d(latent_dim),
            nn.Linear(latent_dim, 16),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(16, latent_dim),
            nn.Tanh(),
        )

        # 3. Final classification head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(latent_dim),
            nn.Linear(latent_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> Any:
        latent_features = self.backbone(x)
        dense_out = self.dense_layer(latent_features)
        logits = self.classifier(dense_out)

        if return_internals:
            return logits, {
                "latent_features": latent_features.detach(),
                "dense_out": dense_out.detach(),
            }
        return logits
