"""Barren Plateau Diagnostic and Quantum Gradient Variance Analyzer.

Investigates the vanishing gradient problem in Parameterized Quantum Circuits (PQCs):
    Var_θ [ ∂⟨O⟩ / ∂θ_k ] ~ O(2^{-n})
Evaluates whether gradients vanish exponentially with qubit count or circuit depth.
"""


import numpy as np
import pennylane as qml
import torch

from ..circuits.ansatz import real_amplitudes_ansatz, strongly_entangling_ansatz
from ..circuits.feature_maps import angle_embedding


def compute_gradient_variance(
    n_qubits: int,
    q_depth: int = 2,
    num_samples: int = 50,
    ansatz_type: str = "strongly_entangling",
    backend: str = "default.qubit",
) -> float:
    """Computes the empirical variance of the gradient of the first parameter across random initializations."""
    dev = qml.device(backend, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def circuit(inputs, weights):
        angle_embedding(inputs, wires=range(n_qubits))
        if "real" in ansatz_type:
            real_amplitudes_ansatz(weights, wires=range(n_qubits))
        else:
            strongly_entangling_ansatz(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))

    gradients = []
    dummy_input = torch.zeros(n_qubits, dtype=torch.float32)

    for _ in range(num_samples):
        if "real" in ansatz_type:
            weights = torch.rand((q_depth + 1, n_qubits), requires_grad=True) * 2 * np.pi
        else:
            weights = torch.rand((q_depth, n_qubits, 3), requires_grad=True) * 2 * np.pi

        expval = circuit(dummy_input, weights)
        expval.backward()

        # Extract gradient of the very first weight parameter
        grad_val = weights.grad.flatten()[0].item()
        gradients.append(grad_val)

    variance = float(np.var(gradients))
    return variance


def analyze_barren_plateau(
    qubit_range: list[int] = [2, 3, 4, 5, 6],
    depths: list[int] = [1, 2, 4],
    samples_per_point: int = 30,
) -> dict[str, dict[int, list[float]]]:
    """Runs a parameter sweep analyzing gradient variance as a function of qubits and depths."""
    results = {}
    for d in depths:
        results[d] = []
        for n in qubit_range:
            var = compute_gradient_variance(n_qubits=n, q_depth=d, num_samples=samples_per_point)
            results[d].append(var)
    return results
