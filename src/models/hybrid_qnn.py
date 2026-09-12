"""Hybrid Quantum-Classical Neural Network (HQ-MedVision).

Combines a deep classical convolutional feature extractor with a Variational
Quantum Circuit (PQC) layer differentiable via PennyLane's TorchLayer.
"""

from typing import Any

import pennylane as qml
import torch
import torch.nn as nn

from ..circuits.ansatz import get_ansatz, get_ansatz_weight_shape
from ..circuits.feature_maps import get_feature_map
from .backbone import get_backbone


class HybridQNN(nn.Module):
    """End-to-end Hybrid Quantum-Classical Deep Classifier for MRI imaging."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        n_qubits: int = 4,
        q_depth: int = 2,
        backbone_name: str = "custom_conv",
        feature_map_type: str = "angle",
        ansatz_type: str = "strongly_entangling",
        backend: str = "default.qubit",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.q_depth = q_depth
        self.num_classes = num_classes
        self.feature_map_type = feature_map_type
        self.ansatz_type = ansatz_type
        self.backend = backend

        # 1. Classical Feature Extraction Backbone
        self.backbone = get_backbone(
            name=backbone_name,
            in_channels=in_channels,
            latent_dim=n_qubits,
            dropout=dropout,
        )

        # 2. Quantum Device & Circuit Definition
        self.dev = qml.device(backend, wires=n_qubits)
        self.f_map = get_feature_map(feature_map_type)
        self.ansatz = get_ansatz(ansatz_type)
        weight_shape = get_ansatz_weight_shape(ansatz_type, n_qubits, q_depth)

        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def _circuit(inputs, weights):
            # Encode classical features
            self.f_map(inputs, wires=range(self.n_qubits))
            # Apply parameterized ansatz
            self.ansatz(weights, wires=range(self.n_qubits))
            # Measure Pauli-Z expectation values across all qubits
            return [qml.expval(qml.PauliZ(w)) for w in range(self.n_qubits)]

        # 3. TorchLayer wrapper for seamless PyTorch backprop
        weight_shapes = {"weights": weight_shape}
        self.quantum_layer = qml.qnn.TorchLayer(_circuit, weight_shapes)

        # 4. Final Classification Head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, num_classes),
        )

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> Any:
        """Forward pass.

        Args:
            x: Input batch of MRI scans (B, C, H, W).
            return_internals: If True, returns dict with latent features and quantum expectations.

        Returns:
            Logits tensor (B, num_classes), or (logits, internals_dict).
        """
        # Step 1: Classical downsampling & bottleneck projection
        latent_features = self.backbone(x)  # (B, n_qubits)

        # Step 2: Quantum circuit execution (PQC)
        quantum_expvals = self.quantum_layer(latent_features)  # (B, n_qubits)

        # Step 3: Classification head
        logits = self.classifier(quantum_expvals)  # (B, num_classes)

        if return_internals:
            return logits, {
                "latent_features": latent_features.detach(),
                "quantum_expvals": quantum_expvals.detach(),
            }
        return logits
