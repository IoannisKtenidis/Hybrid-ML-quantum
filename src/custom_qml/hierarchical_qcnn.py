"""Custom First-Principles Hierarchical Quantum Convolutional Neural Network (QCNN).

Implementation of the Cong-Choi-Lukin architecture:
(Cong, Choi, Lukin, Nature Physics 15, 1273–1278, 2019: "Quantum convolutional neural networks").

Key mechanism:
1. Quantum Convolution (QConv): 2-qubit parameterized unitary blocks sliding across nearest neighbors.
2. Quantum Pooling (QPool): Controlled rotations that reduce the number of active qubits by half:
   N_qubits -> N/2 -> ... -> 1
3. Readout: Final remaining qubit measurement ⟨Z_readout⟩.
Proven immunity to barren plateaus due to logarithmic circuit depth and local reduction.
"""

from typing import Any

import pennylane as qml
import torch
import torch.nn as nn

from ..models.backbone import get_backbone


def custom_2qubit_conv_block(w1: int, w2: int, params: torch.Tensor):
    """General 2-qubit parameterized convolutional unitary (6 parameters).

    Decomposition:
    (Rz ⊗ Ry) -> CNOT -> (Rz ⊗ Ry) -> CNOT -> (Rx ⊗ Rx)
    """
    qml.RZ(params[0], wires=w1)
    qml.RY(params[1], wires=w2)
    qml.CNOT(wires=[w1, w2])
    qml.RZ(params[2], wires=w1)
    qml.RY(params[3], wires=w2)
    qml.CNOT(wires=[w2, w1])
    qml.RX(params[4], wires=w1)
    qml.RX(params[5], wires=w2)


def custom_pooling_block(control_wire: int, target_wire: int, params: torch.Tensor):
    """Quantum pooling reduction transferring entropy from control to target qubit (3 parameters)."""
    qml.CRZ(params[0], wires=[control_wire, target_wire])
    qml.CRY(params[1], wires=[control_wire, target_wire])
    qml.CRX(params[2], wires=[control_wire, target_wire])


class HierarchicalQCNNCircuit(nn.Module):
    """First-principles 4-qubit Hierarchical QCNN circuit."""

    def __init__(self, backend: str = "default.qubit"):
        super().__init__()
        self.n_qubits = 4
        self.dev = qml.device(backend, wires=self.n_qubits)

        # Parameter tensors:
        # Conv Layer 1: 2 blocks (nearest neighbor + staggered) = 2 * 6 = 12 params
        self.conv1_weights = nn.Parameter(torch.randn(2, 6) * 0.2)
        # Pool Layer 1: 1 block (wires 0->1 and 2->3 share weights) = 3 params
        self.pool1_weights = nn.Parameter(torch.randn(3) * 0.2)
        # Conv Layer 2: 1 block between remaining active wires (1 and 3) = 6 params
        self.conv2_weights = nn.Parameter(torch.randn(6) * 0.2)
        # Pool Layer 2: 1 block from wire 1 to wire 3 = 3 params
        self.pool2_weights = nn.Parameter(torch.randn(3) * 0.2)

        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def _circuit(x, c1_w, p1_w, c2_w, p2_w):
            # 1. State Encoding: Angle embedding of the 4 features
            for i in range(4):
                qml.RY(x[i], wires=i)

            # 2. Convolution Stage 1 (All 4 wires active)
            # Nearest neighbors: (0, 1) and (2, 3)
            custom_2qubit_conv_block(0, 1, c1_w[0])
            custom_2qubit_conv_block(2, 3, c1_w[0])
            # Shifted / Staggered: (1, 2) and (3, 0)
            custom_2qubit_conv_block(1, 2, c1_w[1])
            custom_2qubit_conv_block(3, 0, c1_w[1])

            # 3. Pooling Stage 1 (Reduces from 4 to 2 active wires: 1 and 3)
            custom_pooling_block(0, 1, p1_w)
            custom_pooling_block(2, 3, p1_w)

            # 4. Convolution Stage 2 (Between remaining wires 1 and 3)
            custom_2qubit_conv_block(1, 3, c2_w)

            # 5. Pooling Stage 2 (Reduces from 2 to 1 active wire: wire 3)
            custom_pooling_block(1, 3, p2_w)

            # 6. Readout: Pauli-Z expectation value on final surviving wire 3
            return qml.expval(qml.PauliZ(3))

        self.qnode = _circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Runs QCNN for batch of inputs x (B, 4)."""
        batch_size = x.shape[0]
        results = []

        for b in range(batch_size):
            out = self.qnode(
                x[b],
                self.conv1_weights,
                self.pool1_weights,
                self.conv2_weights,
                self.pool2_weights,
            )
            results.append(out)

        return torch.stack(results).unsqueeze(1).float()  # (B, 1) in float32


class HierarchicalQCNN(nn.Module):
    """Pure QCNN Classifier for 4-dimensional feature vectors."""

    def __init__(self, num_classes: int = 2, backend: str = "default.qubit"):
        super().__init__()
        self.circuit = HierarchicalQCNNCircuit(backend=backend)
        self.head = nn.Linear(1, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expval = self.circuit(x)  # (B, 1)
        logits = self.head(expval)  # (B, num_classes)
        return logits


class HierarchicalQCNNModel(nn.Module):
    """Full Vision Model: Classical Backbone + From-Scratch Hierarchical QCNN."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        backbone_name: str = "custom_conv",
        backend: str = "default.qubit",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone = get_backbone(
            name=backbone_name,
            in_channels=in_channels,
            latent_dim=4,  # 4 features for 4-qubit hierarchical QCNN
            dropout=dropout,
        )
        self.qcnn = HierarchicalQCNNCircuit(backend=backend)
        self.head = nn.Sequential(
            nn.Linear(1, 4),
            nn.ReLU(inplace=True),
            nn.Linear(4, num_classes),
        )

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> Any:
        latent = self.backbone(x)  # (B, 4)
        expval = self.qcnn(latent)  # (B, 1)
        logits = self.head(expval)  # (B, num_classes)

        if return_internals:
            return logits, {
                "latent_features": latent.detach(),
                "qcnn_expval": expval.detach(),
            }
        return logits
