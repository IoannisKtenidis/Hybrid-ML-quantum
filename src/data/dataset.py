"""Brain MRI PyTorch Dataset and DataLoader factory."""

import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .preprocessor import MRIPreprocessor

# Standard class mapping for Brain Tumor MRI datasets
DEFAULT_BINARY_MAPPING = {
    "no_tumor": 0,
    "notumor": 0,
    "healthy": 0,
    "normal": 0,
    "negative": 0,
    "tumor": 1,
    "glioma": 1,
    "meningioma": 1,
    "pituitary": 1,
    "positive": 1,
}

DEFAULT_MULTICLASS_MAPPING = {
    "no_tumor": 0,
    "notumor": 0,
    "healthy": 0,
    "normal": 0,
    "glioma": 1,
    "meningioma": 2,
    "pituitary": 3,
}


class BrainMRIDataset(Dataset):
    """PyTorch Dataset for MRI slices loaded from disk."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        transform=None,
        in_channels: int = 1,
    ):
        """
        Args:
            samples: List of (image_path, label_id) tuples.
            transform: Torchvision transform pipeline.
            in_channels: 1 for Grayscale, 3 for RGB.
        """
        self.samples = samples
        self.transform = transform
        self.in_channels = in_channels

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        try:
            image = Image.open(img_path)
            if self.in_channels == 1:
                image = image.convert("L")
            else:
                image = image.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Failed to load image at {img_path}: {e}")

        if self.transform:
            image = self.transform(image)

        return image, label


def scan_mri_directory(
    root_dir: Path,
    num_classes: int = 2,
) -> tuple[list[tuple[Path, int]], dict[int, str]]:
    """Recursively scans a directory for image files and maps folder names to integer labels.

    Supports both standard folder layouts:
    - root_dir / class_name / image.jpg
    - root_dir / (train|test) / class_name / image.jpg
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    samples: list[tuple[Path, int]] = []
    class_mapping = DEFAULT_BINARY_MAPPING if num_classes == 2 else DEFAULT_MULTICLASS_MAPPING
    reverse_map: dict[int, str] = {}

    # Find all subdirectories that contain image files
    for root, _, files in os.walk(root_dir):
        img_files = [f for f in files if Path(f).suffix.lower() in valid_exts]
        if not img_files:
            continue

        folder_name = Path(root).name.lower().replace(" ", "_").replace("-", "_")
        # Check if folder_name matches our known dictionary
        label = None
        for key, val in class_mapping.items():
            if key in folder_name:
                label = val
                reverse_map[val] = key
                break

        # Fallback if unknown name: infer class dynamically
        if label is None:
            continue

        for f in img_files:
            samples.append((Path(root) / f, label))

    if not samples:
        # Fallback: simple binary partition if folders are class_0 and class_1
        for subfolder in root_dir.glob("*"):
            if subfolder.is_dir():
                folder_name = subfolder.name.lower()
                label = 1 if ("tumor" in folder_name or "pos" in folder_name or "1" in folder_name) else 0
                for f in subfolder.glob("*.*"):
                    if f.suffix.lower() in valid_exts:
                        samples.append((f, label))
                reverse_map[label] = folder_name

    # Set default class names if missing
    if num_classes == 2:
        reverse_map.setdefault(0, "No Tumor (Healthy)")
        reverse_map.setdefault(1, "Tumor Detected")

    return samples, reverse_map


def get_dataloaders(
    data_dir: Path,
    image_size: int = 128,
    in_channels: int = 1,
    batch_size: int = 16,
    num_classes: int = 2,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[int, str]]:
    """Creates Train, Validation, and Test DataLoaders from a data directory.

    Returns:
        (train_loader, val_loader, test_loader, class_names_map)
    """
    preprocessor = MRIPreprocessor(image_size=image_size, in_channels=in_channels)
    samples, class_map = scan_mri_directory(data_dir, num_classes=num_classes)

    if not samples:
        raise ValueError(f"No image files found in {data_dir}. Run dataset generator or downloader first.")

    # Deterministic shuffle
    rng = random.Random(seed)
    rng.shuffle(samples)

    total_count = len(samples)
    test_count = max(1, int(total_count * test_split))
    val_count = max(1, int(total_count * val_split))
    train_count = total_count - test_count - val_count

    if train_count <= 0:
        raise ValueError(f"Dataset too small ({total_count} samples) for the requested train/val/test split.")

    train_samples = samples[:train_count]
    val_samples = samples[train_count : train_count + val_count]
    test_samples = samples[train_count + val_count :]

    train_dataset = BrainMRIDataset(train_samples, transform=preprocessor.train_transforms, in_channels=in_channels)
    val_dataset = BrainMRIDataset(val_samples, transform=preprocessor.eval_transforms, in_channels=in_channels)
    test_dataset = BrainMRIDataset(test_samples, transform=preprocessor.eval_transforms, in_channels=in_channels)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, class_map
