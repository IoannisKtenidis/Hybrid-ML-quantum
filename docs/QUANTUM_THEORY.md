# Mathematical & Quantum Theory of HQ-MedVision

## 1. Quantum State Representation & Hilbert Space Embedding

In classical machine learning, an input image vector $\mathbf{x} \in \mathbb{R}^D$ is classified via hyperplanes in Euclidean space. In Quantum Machine Learning (QML), classical data is mapped into a complex projective Hilbert space:
$$\Phi: \mathbb{R}^D \to \mathcal{H}, \quad \mathbf{x} \mapsto |\psi(\mathbf{x})\rangle \in \mathcal{H} \cong \mathbb{C}^{2^n}$$
where $n$ is the number of qubits, providing an exponentially large state space $\dim(\mathcal{H}) = 2^n$.

### 1.1 Angle Embedding
For a feature vector $\vec{\theta} = (\theta_0, \dots, \theta_{n-1}) \in [-\pi, \pi]^n$, single-qubit rotation gates prepare the product state:
$$|\psi(\vec{\theta})\rangle = \bigotimes_{i=0}^{n-1} R_y(\theta_i) |0\rangle = \bigotimes_{i=0}^{n-1} \left[ \cos\left(\frac{\theta_i}{2}\right)|0\rangle + \sin\left(\frac{\theta_i}{2}\right)|1\rangle \right]$$

### 1.2 Second-Order Non-Linear ZZ-Feature Map
To capture non-linear cross-feature correlations between MRI spatial features, we implement the unitary:
$$\mathcal{U}_{\text{ZZ}}(\vec{\theta}) = \exp\left( i \sum_{j} \theta_j Z_j + i \sum_{j < k} (\pi - \theta_j)(\pi - \theta_k) Z_j Z_k \right) H^{\otimes n}$$
Because computing classically the matrix elements of $\mathcal{U}_{\text{ZZ}}$ is conjectured to be classically intractable for large $n$, this feature map forms the basis for potential quantum advantage.

---

## 2. Quantum Kernel Methods (Fidelity RKHS)

The quantum kernel computes the transition probability (state fidelity) between two data-encoded quantum states:
$$K(\mathbf{x}_i, \mathbf{x}_j) = |\langle \psi(\mathbf{x}_i) | \psi(\mathbf{x}_j) \rangle|^2 = \mathrm{Tr}\left[ \rho(\mathbf{x}_i) \rho(\mathbf{x}_j) \right]$$
where $\rho(\mathbf{x}) = |\psi(\mathbf{x})\rangle\langle\psi(\mathbf{x})|$.

By Mercer's theorem, since $K(\mathbf{x}_i, \mathbf{x}_j)$ is symmetric and positive semi-definite, it defines a valid reproducing kernel. An optimal separating hyperplane in $\mathcal{H}$ is found via dual convex optimization:
$$\max_{\alpha} \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i,j=1}^N \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j)$$
subject to $0 \le \alpha_i \le C$ and $\sum_i \alpha_i y_i = 0$.

---

## 3. The Barren Plateau Phenomenon & Gradient Scaling

A fundamental obstacle in training deep Parameterized Quantum Circuits (PQCs) is the **Barren Plateau theorem** (McClean et al., 2018; Cerezo et al., 2021). 

If a circuit forms a 2-design over the Haar measure (e.g., deep random ansätze), the variance of the cost function gradient vanishes exponentially with the number of qubits $n$:
$$\mathrm{Var}_{\theta}\left[ \frac{\partial \langle \hat{O} \rangle}{\partial \theta_k} \right] \in \mathcal{O}\left( \frac{1}{2^n} \right)$$

### Mitigation Strategies in HQ-MedVision:
1. **Local Observables**: Instead of measuring global operators ($|0\dots0\rangle\langle0\dots0|$), we measure individual single-qubit Pauli-Z operators $\hat{Z}_i$, where variances decay polynomially ($\mathcal{O}(1/\mathrm{poly}(n))$) for shallow depths.
2. **Shallow Entanglement Depth**: Limiting variational depth to $L \in \{2, 3, 4\}$ prevents the parameter distribution from reaching full 2-design randomness.
3. **Classical Pre-conditioning**: The classical backbone initializes the representation with meaningful features, preventing random state diffusion.
