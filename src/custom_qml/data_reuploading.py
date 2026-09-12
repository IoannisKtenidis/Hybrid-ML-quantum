"""Custom First-Principles Data Re-Uploading Quantum Classifier.

Implementation of the universal quantum classifier introduced by Adrián Pérez-Salinas et al.
(Quantum 4, 226, 2020: "Data re-uploading for a universal quantum classifier").

Key mechanism:
Instead of a single initial state-preparation step, classical features x are re-uploaded
at every layer interleaved with trainable variational rotations and entangling gates:
    U(x, θ) = ∏_{l=1}^L [ U_entangle · ⨂_{q=1}^N R(w_{l,q} ⊙ x + b_{l,q}) ]
acting as a non-linear Fourier series universal approximator.
"""

from typing import Any

import pennylane as qml
import torch
import torch.nn as nn

from ..models.backbone import get_backbone


def u3_rotation(angles: torch.Tensor, wire: int):
    """Applies a universal single-qubit Euler rotation U3(θ, φ, λ) = Rz(φ) · Ry(θ) · Rz(λ)."""
    # angles shape: (3,) -> [theta, phi, lam]
    qml.RZ(angles[2], wires=wire)
    qml.RY(angles[0], wires=wire)
    qml.RZ(angles[1], wires=wire)


class DataReuploadingCircuit(nn.Module):
    """From-scratch multi-layer Data Re-Uploading Quantum Circuit using PennyLane primitives."""

    def __init__(
        self,
        n_qubits: int = 4,
        n_layers: int = 3,
        feature_dim: int = 4,
        backend: str = "default.qubit",
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.feature_dim = feature_dim
        self.dev = qml.device(backend, wires=n_qubits)

        # Trainable scale and bias parameters for each layer and qubit:
        # For each layer l and qubit q, we compute 3 Euler angles:
        # θ_{l, q, k} = w_{l, q, k} · x_k + b_{l, q, k}  for k in {0, 1, 2}
        self.weights = nn.Parameter(
            torch.randn(n_layers, n_qubits, 3, feature_dim) * 0.1
        )
        self.biases = nn.Parameter(
            torch.zeros(n_layers, n_qubits, 3)
        )

        # Build QNode
        @qml.qnode(self.dev, interface="torch", diff_method="best")
        def _circuit(angles_tensor):
            # angles_tensor shape: (n_layers, n_qubits, 3)
            for l_idx in range(self.n_layers):
                # 1. Single-qubit parameterized rotations with re-uploaded features
                for q_idx in range(self.n_qubits):
                    u3_rotation(angles_tensor[l_idx, q_idx], wire=q_idx)

                # 2. Entangling layer (Circular CNOT ladder)
                if self.n_qubits > 1:
                    for q_idx in range(self.n_qubits):
                        next_q = (q_idx + 1) % self.n_qubits
                        qml.CNOT(wires=[q_idx, next_q])

            # Measure Pauli-Z observables
            return [qml.expval(qml.PauliZ(w)) for w in range(self.n_qubits)]

        self.qnode = _circuit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Executes the re-uploading circuit for a batch of features x (B, feature_dim)."""
        batch_size = x.shape[0]
        expvals_list = []

        for b in range(batch_size):
            x_sample = x[b]  # shape: (feature_dim,)
            # Compute Euler angles: (n_layers, n_qubits, 3)
            # angles[l, q, k] = dot(weights[l, q, k], x_sample) + biases[l, q, k]
            angles = torch.einsum("lqkf,f->lqk", self.weights, x_sample) + self.biases
            # Execute circuit
            z_measurements = self.qnode(angles)
            expvals_list.append(torch.stack(z_measurements))

        return torch.stack(expvals_list).float()  # (B, n_qubits) in float32


class DataReuploadingClassifier(nn.Module):
    """End-to-end Data Re-Uploading Classifier directly on feature vectors."""

    def __init__(
        self,
        feature_dim: int = 4,
        num_classes: int = 2,
        n_qubits: int = 4,
        n_layers: int = 3,
        backend: str = "default.qubit",
    ):
        super().__init__()
        self.circuit = DataReuploadingCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
            feature_dim=feature_dim,
            backend=backend,
        )
        self.head = nn.Linear(n_qubits, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expvals = self.circuit(x)
        logits = self.head(expvals)
        return logits


class DataReuploadingQNN(nn.Module):
    """Full Vision Model: Classical Backbone + Custom Data Re-Uploading Quantum Layer."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 2,
        n_qubits: int = 4,
        n_layers: int = 3,
        backbone_name: str = "custom_conv",
        backend: str = "default.qubit",
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.num_classes = num_classes

        # 1. Classical Feature Extractor
        self.backbone = get_backbone(
            name=backbone_name,
            in_channels=in_channels,
            latent_dim=n_qubits,
            dropout=dropout,
        )

        # 2. Custom Data Re-Uploading Quantum Circuit
        self.quantum_circuit = DataReuploadingCircuit(
            n_qubits=n_qubits,
            n_layers=n_layers,
            feature_dim=n_qubits,
            backend=backend,
        )

        # 3. Readout classification head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(n_qubits),
            nn.Linear(n_qubits, num_classes),
        )

    def forward(self, x: torch.Tensor, return_internals: bool = False) -> Any:
        latent_features = self.backbone(x)  # (B, n_qubits)
        quantum_expvals = self.quantum_circuit(latent_features)  # (B, n_qubits)
        logits = self.classifier(quantum_expvals)  # (B, num_classes)

        if return_internals:
            return logits, {
                "latent_features": latent_features.detach(),
                "quantum_expvals": quantum_expvals.detach(),
            }
        return logits
