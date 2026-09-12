# HQ-MedVision: System Architecture

## 1. High-Level Architectural Flow

```
[Raw MRI Image] (128x128 Grayscale)
       │
       ▼
[Data Preprocessing & Augmentation] (Resize, Contrast Normalization, Horizontal Flip)
       │
       ▼
[Classical CNN Backbone] (3-Stage ConvNet or ResNet-18)
       │
       ▼
[Bottleneck Latent Projection] (Linear + Tanh -> θ ∈ [-π, π]^n)
       │
       ▼
[Quantum Variational Circuit (PQC)]
   ├── 1. Quantum State Preparation: |ψ(θ)⟩ = U_enc(θ)|0...0⟩
   ├── 2. Variational Entangling Ansatz: |Φ(θ, W)⟩ = U_ansatz(W)|ψ(θ)⟩
   └── 3. Quantum Observables: ⟨Z_i⟩ = ⟨Φ| σ_z^(i) |Φ⟩ ∈ [-1, 1]
       │
       ▼
[Batch Normalization & Linear Head]
       │
       ▼
[Diagnostic Softmax Probabilities] -> P(Tumor) vs P(Healthy)
```

---

## 2. Component Details

### 2.1 Classical Feature Extractor Backbone (`src/models/backbone.py`)
- **CustomConvBackbone**:
  - 3 sequential convolutional stages with 16, 32, and 64 feature filters ($3\times3$ kernels, stride 1, padding 1).
  - Batch normalization after each convolution for gradient stabilization.
  - Max pooling ($2\times2$) reducing spatial resolution from $128\times128 \to 16\times16$.
  - Adaptive Average Pooling to $(2, 2)$ followed by a dense bottleneck mapping $64 \times 2 \times 2 \to 32 \to n_{\text{qubits}}$.
  - Tanh activation multiplied by $\pi$ guarantees continuous rotation angles $\theta_i \in [-\pi, \pi]$.

### 2.2 Quantum Circuit Layer (`src/circuits/`)
- **Feature Map ($U_{\text{enc}}$)**:
  - Default: **Angle Embedding** ($R_y(\theta_i)$ rotations on each wire).
  - Option: **ZZ-Feature Map** ($H^{\otimes n} \to R_z(2\theta_i) \to \text{CNOT} \to R_z(2(\pi-\theta_i)(\pi-\theta_j)) \to \text{CNOT}$), introducing 2nd-order non-linear data correlations.
- **Variational Ansatz ($U_{\text{ansatz}}$)**:
  - **Strongly Entangling Layers**: Parameterized single-qubit arbitrary Euler rotations ($R_x, R_y, R_z$) combined with periodic circular CNOT entanglement.
  - **RealAmplitudes**: Real-valued $R_y$ rotations interleaved with linear CNOT entanglement (directly matching Qiskit's RealAmplitudes).
  - **QCNN Ansatz**: Hierarchical 2-qubit convolutional unitaries combined with controlled-rotation pooling.
- **Measurements**:
  - Pauli-Z expectation values: $\langle \hat{Z}_i \rangle = \langle \Phi | \hat{Z}_i | \Phi \rangle \in [-1, 1]$.
  - Produces an $n_{\text{qubits}}$-dimensional expectation vector fed to the classical classification head.

### 2.3 Optimization & Differentiation
- Handled end-to-end via PyTorch autograd through PennyLane's `TorchLayer`.
- Gradients computed via the **Parameter-Shift Rule**:
  $$\frac{\partial \langle \hat{O} \rangle}{\partial \theta_k} = \frac{\langle \hat{O} \rangle_{\theta_k + \frac{\pi}{2}} - \langle \hat{O} \rangle_{\theta_k - \frac{\pi}{2}}}{2}$$
- Optimizer: **AdamW** with weight decay ($10^{-4}$) and gradient clipping ($1.0$).
