"""Quantum Kernel Support Vector Machine (QSVM) for MRI Classification.

Direct extension of course Lesson 11 (Quantum Kernel Methods).
Uses deep CNN embeddings passed into a quantum Hilbert kernel matrix:
    K_ij = |⟨ψ(x_i)|ψ(x_j)⟩|²
which is subsequently solved via standard dual Quadratic Programming (QP).
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.svm import SVC

from ..circuits.kernels import QuantumKernelComputer


class QuantumSVMClassifier:
    """Hybrid deep-feature Quantum Support Vector Machine."""

    def __init__(
        self,
        n_qubits: int = 4,
        feature_map_type: str = "angle",
        C: float = 1.0,
        backend: str = "default.qubit",
    ):
        self.n_qubits = n_qubits
        self.feature_map_type = feature_map_type
        self.C = C
        self.kernel_computer = QuantumKernelComputer(
            n_qubits=n_qubits,
            feature_map_type=feature_map_type,
            backend=backend,
        )
        self.svm = SVC(kernel="precomputed", C=C, probability=True)
        self.X_train_features: np.ndarray | None = None

    def extract_features(self, backbone: nn.Module, dataloader, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
        """Extracts low-dimensional latent embeddings from image dataloader using a trained backbone."""
        backbone.eval()
        features_list = []
        labels_list = []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                feats = backbone(images)
                features_list.append(feats.cpu().numpy())
                labels_list.append(labels.numpy())

        X = np.concatenate(features_list, axis=0)
        y = np.concatenate(labels_list, axis=0)
        return X, y

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, progress_callback=None) -> "QuantumSVMClassifier":
        """Computes training quantum Gram matrix and fits SVM."""
        self.X_train_features = X_train
        K_train = self.kernel_computer.compute_matrix(X_train, progress_callback=progress_callback)
        self.svm.fit(K_train, y_train)
        return self

    def predict(self, X_test: np.ndarray, progress_callback=None) -> np.ndarray:
        """Computes cross kernel matrix and predicts class labels."""
        if self.X_train_features is None:
            raise RuntimeError("Model must be fitted before predict.")
        K_test = self.kernel_computer.compute_matrix(X_test, self.X_train_features, progress_callback=progress_callback)
        return self.svm.predict(K_test)

    def predict_proba(self, X_test: np.ndarray, progress_callback=None) -> np.ndarray:
        """Computes cross kernel matrix and outputs calibrated probabilities."""
        if self.X_train_features is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        K_test = self.kernel_computer.compute_matrix(X_test, self.X_train_features, progress_callback=progress_callback)
        return self.svm.predict_proba(K_test)
