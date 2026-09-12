"""Tests for Hybrid QNN and Classical Baseline Model Architectures."""

from src.models.classical_baseline import ClassicalCNN
from src.models.hybrid_qnn import HybridQNN


def test_hybrid_qnn_forward_and_backward(dummy_batch_tensor):
    model = HybridQNN(
        in_channels=1,
        num_classes=2,
        n_qubits=4,
        q_depth=1,
        backbone_name="custom_conv",
    )
    # Forward pass
    logits, internals = model(dummy_batch_tensor, return_internals=True)
    assert logits.shape == (4, 2)
    assert internals["latent_features"].shape == (4, 4)
    assert internals["quantum_expvals"].shape == (4, 4)

    # Backward autograd pass
    loss = logits.sum()
    loss.backward()

    # Verify gradients flowed to both classical backbone and quantum weights
    for param in model.backbone.parameters():
        if param.requires_grad:
            assert param.grad is not None
            break

    assert model.quantum_layer.weights.grad is not None


def test_classical_cnn_forward_and_backward(dummy_batch_tensor):
    model = ClassicalCNN(
        in_channels=1,
        num_classes=2,
        latent_dim=4,
        backbone_name="custom_conv",
    )
    logits, internals = model(dummy_batch_tensor, return_internals=True)
    assert logits.shape == (4, 2)
    assert internals["latent_features"].shape == (4, 4)

    loss = logits.sum()
    loss.backward()

    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None
            break
