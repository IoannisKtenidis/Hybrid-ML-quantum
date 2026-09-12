"""Quanvolutional Neural Network (QuanvNet) Architecture.

Implements the quantum convolutional filter paradigm introduced by
Maxwell Henderson et al. (Quantum Machine Intelligence, 2020).
Applies a parameterized or random entangling quantum circuit as a local 2D kernel
over image patches to extract non-local quantum correlated spatial features.
"""

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class QuanvolutionalFilter(nn.Module):
    """Quantum convolutional kernel operating on 2x2 spatial image patches.

    Transforms each 2x2 patch (4 pixels) into 4 quantum expectation channels.
    """

    def __init__(self, kernel_size: int = 2, stride: int = 2, backend: str = "default.qubit"):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.n_qubits = kernel_size * kernel_size  # 4 qubits for 2x2

        self.dev = qml.device(backend, wires=self.n_qubits)

        # Variational parameters for the entangling filter
        self.weights = nn.Parameter(torch.randn(2, self.n_qubits) * 0.1)

        @qml.qnode(self.dev, interface="torch", diff_method="parameter-shift")
        def _circuit(inputs, weights):
            # Encode patch pixels via Ry angle rotations
            for i in range(self.n_qubits):
                qml.RY(inputs[i], wires=i)

            # Entangling layer 1
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])

            # Variational rotations
            for i in range(self.n_qubits):
                qml.RZ(weights[0, i], wires=i)
                qml.RY(weights[1, i], wires=i)

            # Measure local Pauli-Z expectations
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self.circuit = _circuit

    def forward_patch(self, patch: torch.Tensor) -> torch.Tensor:
        """Processes a single 1D patch of 4 pixels through the quantum circuit."""
        expvals = self.circuit(patch, self.weights)
        return torch.stack(expvals).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies the quanvolutional filter across 2D spatial patches.

        Args:
            x: Tensor of shape (B, 1, H, W)
        Returns:
            Tensor of shape (B, 4, H // stride, W // stride)
        """
        B, C, H, W = x.shape
        out_h = (H - self.kernel_size) // self.stride + 1
        out_w = (W - self.kernel_size) // self.stride + 1

        outputs = []
        for b in range(B):
            channel_maps = torch.zeros((self.n_qubits, out_h, out_w), device=x.device)
            for i in range(out_h):
                for j in range(out_w):
                    r = i * self.stride
                    c = j * self.stride
                    # Extract 2x2 patch
                    patch = x[b, 0, r:r + self.kernel_size, c:c + self.kernel_size].flatten()
                    # Rescale to [-pi, pi]
                    patch_scaled = patch * np.pi
                    expval = self.forward_patch(patch_scaled)
                    channel_maps[:, i, j] = expval
            outputs.append(channel_maps)

        return torch.stack(outputs)


class QuanvNetClassifier(nn.Module):
    """End-to-End Quanvolutional Neural Network for MRI Brain Tumor Classification.

    Architecture:
      Input MRI (1x32x32) -> Quanvolutional Filter (4 channels) -> Conv2D -> Dense Head.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 2):
        super().__init__()
        self.quanv = QuanvolutionalFilter(kernel_size=2, stride=2)
        # 32x32 -> 16x16 with 4 channels
        self.conv_post = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(16 * 4 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor, return_internals: bool = False):
        # Resize or downsample if image is 128x128 to 32x32 for high simulation speed
        if x.shape[-1] > 32:
            x_down = nn.functional.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        else:
            x_down = x

        q_features = self.quanv(x_down)
        feats = self.conv_post(q_features)
        logits = self.classifier(feats)

        if return_internals:
            internals = {
                "quanv_features": q_features.detach(),
                "latent_features": q_features.mean(dim=(2, 3)),
                "quantum_expvals": q_features.mean(dim=(2, 3)),
            }
            return logits, internals

        return logits
