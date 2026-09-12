"""Tests for Quantum Circuits, Feature Maps, Ansätze, and Kernels."""

import numpy as np
import pennylane as qml
import torch

from src.circuits.ansatz import get_ansatz, get_ansatz_weight_shape
from src.circuits.feature_maps import get_feature_map
from src.circuits.kernels import QuantumKernelComputer


def test_feature_maps():
    dev = qml.device("default.qubit", wires=2)

    for map_name in ["angle", "zz"]:
        f_map = get_feature_map(map_name)

        @qml.qnode(dev)
        def circuit(x):
            f_map(x, wires=range(2))
            return [qml.expval(qml.PauliZ(w)) for w in range(2)]

        inputs = torch.tensor([0.5, 1.2], dtype=torch.float32)
        res = circuit(inputs)
        assert len(res) == 2
        for r in res:
            assert -1.0 <= float(r) <= 1.0


def test_ansatz_forward_and_backward():
    dev = qml.device("default.qubit", wires=2)

    for ansatz_name in ["strongly_entangling", "real_amplitudes"]:
        ansatz = get_ansatz(ansatz_name)
        shape = get_ansatz_weight_shape(ansatz_name, n_qubits=2, q_depth=1)

        @qml.qnode(dev, interface="torch", diff_method="best")
        def circuit(w):
            ansatz(w, wires=range(2))
            return qml.expval(qml.PauliZ(0))

        weights = torch.randn(shape, requires_grad=True)
        res = circuit(weights)
        res.backward()

        assert weights.grad is not None
        assert weights.grad.shape == shape


def test_quantum_kernel_computer():
    qc = QuantumKernelComputer(n_qubits=2, feature_map_type="angle")
    x1 = np.array([0.5, 0.5])
    x2 = np.array([0.5, 0.5])
    x3 = np.array([2.5, 1.0])

    # Self-fidelity must be 1.0
    k_self = qc.evaluate_pair(x1, x2)
    assert np.isclose(k_self, 1.0, atol=1e-3)

    # Cross-fidelity between different vectors must be <= 1.0
    k_cross = qc.evaluate_pair(x1, x3)
    assert 0.0 <= k_cross <= 1.0

    # Gram matrix test
    X = np.array([[0.1, 0.2], [0.8, 0.9], [1.5, 0.3]])
    K = qc.compute_matrix(X)
    assert K.shape == (3, 3)
    assert np.allclose(np.diag(K), 1.0)
    assert np.allclose(K, K.T)  # Symmetric
