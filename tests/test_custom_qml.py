"""Unit tests for Custom From-Scratch QML Architectures (Data Re-Uploading & Hierarchical QCNN)."""

import numpy as np
import torch

from src.custom_qml.data_reuploading import DataReuploadingCircuit, DataReuploadingQNN
from src.custom_qml.hierarchical_qcnn import HierarchicalQCNNCircuit, HierarchicalQCNNModel


def test_data_reuploading_circuit_forward_backward():
    circuit = DataReuploadingCircuit(n_qubits=2, n_layers=2, feature_dim=2)
    x = torch.randn(3, 2)  # Batch of 3 samples, 2 features

    expvals = circuit(x)
    assert expvals.shape == (3, 2)
    # Check that measurements are bounded in [-1, 1]
    assert torch.all(expvals >= -1.0)
    assert torch.all(expvals <= 1.0)

    # Test autograd backward
    loss = expvals.sum()
    loss.backward()
    assert circuit.weights.grad is not None
    assert circuit.biases.grad is not None


def test_data_reuploading_vision_model(dummy_batch_tensor):
    model = DataReuploadingQNN(
        in_channels=1,
        num_classes=2,
        n_qubits=4,
        n_layers=2,
        backbone_name="custom_conv",
    )
    logits, internals = model(dummy_batch_tensor, return_internals=True)
    assert logits.shape == (4, 2)
    assert internals["quantum_expvals"].shape == (4, 4)

    loss = logits.sum()
    loss.backward()
    assert model.quantum_circuit.weights.grad is not None


def test_hierarchical_qcnn_circuit_forward_backward():
    qcnn = HierarchicalQCNNCircuit()
    x = torch.randn(3, 4)  # 4 features for 4-qubit QCNN

    out = qcnn(x)
    assert out.shape == (3, 1)
    assert torch.all(out >= -1.0)
    assert torch.all(out <= 1.0)

    loss = out.sum()
    loss.backward()
    assert qcnn.conv1_weights.grad is not None
    assert qcnn.pool1_weights.grad is not None
    assert qcnn.conv2_weights.grad is not None
    assert qcnn.pool2_weights.grad is not None


def test_hierarchical_qcnn_vision_model(dummy_batch_tensor):
    model = HierarchicalQCNNModel(
        in_channels=1,
        num_classes=2,
        backbone_name="custom_conv",
    )
    logits, internals = model(dummy_batch_tensor, return_internals=True)
    assert logits.shape == (4, 2)
    assert internals["qcnn_expval"].shape == (4, 1)

    loss = logits.sum()
    loss.backward()
    assert model.qcnn.conv1_weights.grad is not None


def test_quanvolutional_model():
    from src.custom_qml.quanvolutional import QuanvNetClassifier
    model = QuanvNetClassifier(in_channels=1, num_classes=2)
    # 1 sample of 1x32x32
    dummy_img = torch.randn(1, 1, 32, 32)
    logits, internals = model(dummy_img, return_internals=True)
    assert logits.shape == (1, 2)
    assert internals["quantum_expvals"].shape == (1, 4)


def test_qsvm_inference():
    import pickle
    from pathlib import Path

    from src.models.qsvm import QuantumSVMClassifier

    ckpt_path = Path("checkpoints/best_qsvm.pt")
    if ckpt_path.exists():
        with open(ckpt_path, "rb") as f:
            data = pickle.load(f)
        qsvm = QuantumSVMClassifier(n_qubits=4, feature_map_type="angle")
        qsvm.svm = data["svm"]
        qsvm.X_train_features = data["X_train_features"]

        dummy_feat = torch.randn(2, 4).numpy()
        probs = qsvm.predict_proba(dummy_feat)
        assert probs.shape == (2, 2)
        assert np.allclose(probs.sum(axis=1), 1.0)

