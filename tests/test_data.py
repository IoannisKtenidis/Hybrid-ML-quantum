"""Tests for Data Loading, Preprocessing, and Dataset Scanning."""

import torch

from src.data.dataset import get_dataloaders, scan_mri_directory
from src.data.preprocessor import MRIPreprocessor


def test_mri_preprocessor_single(dummy_mri_image):
    prep = MRIPreprocessor(image_size=128, in_channels=1)
    tensor = prep.preprocess_single(dummy_mri_image)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (1, 1, 128, 128)
    assert -1.0 <= tensor.min().item() <= 1.0


def test_dataset_scanning(dummy_dataset_dir):
    samples, class_map = scan_mri_directory(dummy_dataset_dir, num_classes=2)
    assert len(samples) == 10  # 5 healthy + 5 tumor
    assert 0 in class_map
    assert 1 in class_map


def test_dataloaders_generation(dummy_dataset_dir):
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        data_dir=dummy_dataset_dir,
        image_size=64,
        in_channels=1,
        batch_size=2,
        num_classes=2,
        val_split=0.2,
        test_split=0.2,
    )
    assert len(train_loader) > 0
    assert len(val_loader) > 0
    assert len(test_loader) > 0

    batch_imgs, batch_lbls = next(iter(train_loader))
    assert batch_imgs.shape[0] == 2
    assert batch_imgs.shape[1:] == (1, 64, 64)
    assert batch_lbls.shape[0] == 2
