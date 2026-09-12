"""Pytest configuration and shared test fixtures."""

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def dummy_mri_image():
    """Generates a 128x128 grayscale PIL Image."""
    arr = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
    return Image.fromarray(arr)


@pytest.fixture
def dummy_batch_tensor():
    """Generates a PyTorch batch tensor of shape (4, 1, 128, 128)."""
    return torch.randn(4, 1, 128, 128)


@pytest.fixture
def dummy_dataset_dir(tmp_path):
    """Creates a temporary folder with synthetic classes."""
    data_dir = tmp_path / "test_mri_data"
    healthy = data_dir / "no_tumor"
    tumor = data_dir / "tumor"
    healthy.mkdir(parents=True)
    tumor.mkdir(parents=True)

    for i in range(5):
        img_h = Image.fromarray(np.random.randint(0, 255, (64, 64), dtype=np.uint8))
        img_t = Image.fromarray(np.random.randint(0, 255, (64, 64), dtype=np.uint8))
        img_h.save(healthy / f"h_{i}.png")
        img_t.save(tumor / f"t_{i}.png")

    return data_dir
