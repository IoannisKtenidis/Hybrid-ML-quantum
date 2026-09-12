"""Parameterized Quantum Circuits (PQC / Variational Ansätze).

Defines trainable variational layers that process quantum states prepared by feature maps.
Supports Strongly Entangling Layers, Real Amplitudes, and Quantum Convolutional (QCNN) blocks.
"""

from collections.abc import Callable

import pennylane as qml
import torch


def strongly_entangling_ansatz(weights: torch.Tensor, wires: range) -> None:
    """Hardware-efficient circuit with parameterized single-qubit rotations and entangling CNOTs.

    Weights shape expected: (layers, n_qubits, 3)
    """
    qml.StronglyEntanglingLayers(weights, wires=wires)


def real_amplitudes_ansatz(weights: torch.Tensor, wires: range) -> None:
    """RealAmplitudes ansatz consisting of Ry single-qubit rotations and linear CNOT entanglement.

    Echoes Qiskit's RealAmplitudes circuit (used in course Lessons 10 & 12).
    Weights shape expected: (layers + 1, n_qubits)
    """
    n_qubits = len(wires)
    reps = weights.shape[0] - 1

    # Initial rotation layer
    for i, w in enumerate(wires):
        qml.RY(weights[0, i], wires=w)

    for r in range(reps):
        # Linear entanglement: CNOT between adjacent qubits
        for i in range(n_qubits - 1):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

        # Variational Ry layer
        for i, w in enumerate(wires):
            qml.RY(weights[r + 1, i], wires=w)


def _qconv_block(w1, w2, params: torch.Tensor) -> None:
    """Two-qubit quantum convolutional block with 6 variational parameters."""
    qml.RZ(params[0], wires=w1)
    qml.RY(params[1], wires=w2)
    qml.CNOT(wires=[w2, w1])
    qml.RZ(params[2], wires=w1)
    qml.RY(params[3], wires=w2)
    qml.CNOT(wires=[w1, w2])
    qml.RX(params[4], wires=w1)
    qml.RX(params[5], wires=w2)


def qcnn_ansatz(weights: torch.Tensor, wires: range) -> None:
    """Hierarchical Quantum Convolutional Neural Network (QCNN) ansatz.

    Applies alternating quantum convolutional layers and quantum pooling reductions.
    Weights shape expected: (num_conv_blocks + num_pool_blocks, 6)
    """
    n_qubits = len(wires)
    # Layer 1: Convolution over nearest neighbors
    param_idx = 0
    for i in range(0, n_qubits, 2):
        if i + 1 < n_qubits and param_idx < weights.shape[0]:
            _qconv_block(wires[i], wires[i + 1], weights[param_idx])
            param_idx += 1

    # Layer 2: Convolution with periodic boundary
    for i in range(1, n_qubits - 1, 2):
        if param_idx < weights.shape[0]:
            _qconv_block(wires[i], wires[i + 1], weights[param_idx])
            param_idx += 1

    # Layer 3: Quantum Pooling via controlled rotations
    for i in range(0, n_qubits, 2):
        if i + 1 < n_qubits and param_idx < weights.shape[0]:
            qml.CRZ(weights[param_idx, 0], wires=[wires[i], wires[i + 1]])
            qml.CRY(weights[param_idx, 1], wires=[wires[i], wires[i + 1]])
            param_idx += 1


def get_ansatz_weight_shape(ansatz_type: str, n_qubits: int, q_depth: int) -> tuple[int, ...]:
    """Returns the expected PyTorch weight tensor shape for a given ansatz."""
    ansatz_type = ansatz_type.lower()
    if ansatz_type in ("strongly_entangling", "stronglyentangling"):
        return (q_depth, n_qubits, 3)
    elif ansatz_type in ("real_amplitudes", "realamplitudes"):
        return (q_depth + 1, n_qubits)
    elif ansatz_type in ("qcnn", "quantum_cnn"):
        # Total blocks roughly 2 * n_qubits
        total_blocks = max(4, n_qubits * q_depth)
        return (total_blocks, 6)
    else:
        raise ValueError(f"Unknown ansatz type: '{ansatz_type}'.")


def get_ansatz(ansatz_type: str = "strongly_entangling") -> Callable:
    """Factory function returning the selected ansatz function."""
    ansatz_type = ansatz_type.lower()
    if ansatz_type in ("strongly_entangling", "stronglyentangling"):
        return strongly_entangling_ansatz
    elif ansatz_type in ("real_amplitudes", "realamplitudes"):
        return real_amplitudes_ansatz
    elif ansatz_type in ("qcnn", "quantum_cnn"):
        return qcnn_ansatz
    else:
        raise ValueError(f"Unknown ansatz type: '{ansatz_type}'. Choose 'strongly_entangling', 'real_amplitudes', or 'qcnn'.")
