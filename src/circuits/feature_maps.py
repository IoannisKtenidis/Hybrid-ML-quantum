"""Quantum Feature Maps (State Preparation / Data Encoding).

Encodes classical continuous feature vectors into quantum Hilbert states |ψ(x)⟩.
Supports Angle Embedding, non-linear ZZ-Feature Maps (echoing Qiskit's ZZFeatureMap),
and Amplitude Embedding.
"""

from collections.abc import Callable

import pennylane as qml
import torch


def angle_embedding(features: torch.Tensor, wires: range, rotation: str = "Y") -> None:
    """Encodes classical features into rotation angles of single-qubit gates.

    Formula: |ψ(x)⟩ = ⨂_i R_rot(x_i) |0⟩
    """
    qml.AngleEmbedding(features=features, wires=wires, rotation=rotation)


def zz_feature_map(features: torch.Tensor, wires: range, reps: int = 1) -> None:
    """Non-linear second-order Pauli-Z expansion feature map (similar to Qiskit ZZFeatureMap).

    Applies:
    1. Hadamard transform H^⨂n
    2. Single-qubit phase rotation Rz(2 * x_i)
    3. Two-qubit ZZ entangling gates exp(i * (π - x_i)(π - x_j) * Z_i Z_j)
    """
    n_qubits = len(wires)
    for _ in range(reps):
        # Layer 1: Superposition
        for w in wires:
            qml.Hadamard(wires=w)

        # Layer 2: Single-qubit phase encoding
        for i, w in enumerate(wires):
            if i < len(features):
                qml.RZ(2.0 * features[i], wires=w)

        # Layer 3: Two-qubit entangling ZZ interactions
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                if i < len(features) and j < len(features):
                    phase = 2.0 * (torch.pi - features[i]) * (torch.pi - features[j])
                    # Decomposed into CNOT - RZ - CNOT
                    qml.CNOT(wires=[wires[i], wires[j]])
                    qml.RZ(phase, wires=wires[j])
                    qml.CNOT(wires=[wires[i], wires[j]])


def amplitude_embedding(features: torch.Tensor, wires: range) -> None:
    """Normalizes and encodes features as the probability amplitudes of the quantum state.

    Formula: |ψ(x)⟩ = ∑_i (x_i / ||x||) |i⟩
    """
    # Normalize features vector to unit L2 norm
    norm = torch.norm(features, p=2)
    normed = features / (norm + 1e-8)
    qml.AmplitudeEmbedding(features=normed, wires=wires, pad_with=0.0, normalize=True)


def get_feature_map(map_type: str = "angle") -> Callable:
    """Factory function returning the selected quantum encoding function."""
    map_type = map_type.lower()
    if map_type in ("angle", "angle_embedding"):
        return angle_embedding
    elif map_type in ("zz", "zz_feature_map", "zzfeaturemap"):
        return zz_feature_map
    elif map_type in ("amplitude", "amplitude_embedding"):
        return amplitude_embedding
    else:
        raise ValueError(f"Unknown quantum feature map type: '{map_type}'. Choose 'angle', 'zz', or 'amplitude'.")
