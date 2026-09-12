"""Fidelity-based Quantum Kernel computation for Support Vector Machines (QSVM).

Computes the inner product (fidelity) between quantum states in the Reproducing
Kernel Hilbert Space (RKHS): K(x_i, x_j) = |⟨ψ(x_i)|ψ(x_j)⟩|²
Direct extension of course Lesson 11 (CustomFidelityQuantumKernel).
"""


import numpy as np
import pennylane as qml
import torch

from .feature_maps import angle_embedding, zz_feature_map


class QuantumKernelComputer:
    """Evaluates quantum kernel matrices using PennyLane statevector fidelity."""

    def __init__(
        self,
        n_qubits: int = 4,
        feature_map_type: str = "angle",
        backend: str = "default.qubit",
    ):
        self.n_qubits = n_qubits
        self.feature_map_type = feature_map_type.lower()
        self.dev = qml.device(backend, wires=n_qubits)

        # Build fidelity circuit
        @qml.qnode(self.dev)
        def _kernel_circuit(x1: torch.Tensor, x2: torch.Tensor):
            # Encode first vector: |ψ(x1)⟩
            if "zz" in self.feature_map_type:
                zz_feature_map(x1, wires=range(self.n_qubits))
                # Apply adjoint (inverse) of feature map on x2
                qml.adjoint(zz_feature_map)(x2, wires=range(self.n_qubits))
            else:
                angle_embedding(x1, wires=range(self.n_qubits))
                qml.adjoint(angle_embedding)(x2, wires=range(self.n_qubits))

            # Fidelity is the probability of measuring all-zero state |0...0⟩
            return qml.probs(wires=range(self.n_qubits))

        self.circuit = _kernel_circuit

    def evaluate_pair(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Computes fidelity K(x1, x2) between two feature vectors."""
        t1 = torch.tensor(x1, dtype=torch.float32)
        t2 = torch.tensor(x2, dtype=torch.float32)
        probs = self.circuit(t1, t2)
        # Probability of state |00...0> (index 0)
        fidelity = float(probs[0])
        return fidelity

    def compute_matrix(
        self,
        X1: np.ndarray,
        X2: np.ndarray | None = None,
        progress_callback=None,
    ) -> np.ndarray:
        """Computes full Gram / Kernel matrix between X1 and X2 (or X1 and X1).

        Args:
            X1: Feature matrix (N, d)
            X2: Optional second feature matrix (M, d). If None, computes symmetric (N, N).
            progress_callback: Optional callable(step, total) for progress bars.

        Returns:
            Kernel matrix of shape (N, M) or (N, N).
        """
        N = len(X1)
        if X2 is None:
            # Symmetric matrix: K(i, i) = 1.0, K(i, j) = K(j, i)
            K = np.eye(N, dtype=np.float64)
            total_ops = N * (N - 1) // 2
            step = 0

            for i in range(N):
                for j in range(i + 1, N):
                    val = self.evaluate_pair(X1[i], X1[j])
                    K[i, j] = val
                    K[j, i] = val
                    step += 1
                    if progress_callback and step % 10 == 0:
                        progress_callback(step, total_ops)
            return K
        else:
            M = len(X2)
            K = np.zeros((N, M), dtype=np.float64)
            total_ops = N * M
            step = 0

            for i in range(N):
                for j in range(M):
                    K[i, j] = self.evaluate_pair(X1[i], X2[j])
                    step += 1
                    if progress_callback and step % 10 == 0:
                        progress_callback(step, total_ops)
            return K
