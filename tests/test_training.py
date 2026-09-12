"""Smoke test for single-epoch training loop and checkpointing."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.classical_baseline import ClassicalCNN
from src.training.trainer import Trainer


def test_trainer_smoke_run(tmp_path):
    # Dummy tensors
    X = torch.randn(8, 1, 64, 64)
    y = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])

    dataset = TensorDataset(X, y)
    loader = DataLoader(dataset, batch_size=4)

    model = ClassicalCNN(in_channels=1, num_classes=2, latent_dim=2)
    trainer = Trainer(
        model=model,
        train_loader=loader,
        val_loader=loader,
        checkpoint_dir=tmp_path / "ckpt",
        early_stopping_patience=2,
    )

    history = trainer.fit(epochs=1)
    assert len(history.train_loss) == 1
    assert len(history.val_loss) == 1
    assert (tmp_path / "ckpt" / "best_model.pt").exists()
