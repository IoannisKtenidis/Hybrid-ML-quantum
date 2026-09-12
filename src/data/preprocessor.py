"""Image preprocessing and transformation pipeline for Brain MRI scans."""

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image


class MRIPreprocessor:
    """Preprocesses raw MRI slices into normalized tensors suitable for classical-quantum networks."""

    def __init__(self, image_size: int = 128, in_channels: int = 1):
        self.image_size = image_size
        self.in_channels = in_channels

        # Standard normalization parameters for medical MRI
        if in_channels == 1:
            norm_mean, norm_std = (0.5,), (0.5,)
        else:
            norm_mean, norm_std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

        # Training transformations with data augmentation
        self.train_transforms = T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(),
            T.Normalize(mean=norm_mean, std=norm_std),
        ])

        # Validation & Testing transformations (deterministic)
        self.eval_transforms = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize(mean=norm_mean, std=norm_std),
        ])

    def preprocess_single(self, image_input) -> torch.Tensor:
        """Preprocesses a single image (PIL Image, numpy array, or path) for real-time inference.

        Args:
            image_input: PIL Image, filepath string, or numpy array.

        Returns:
            torch.Tensor of shape (1, C, H, W).
        """
        if isinstance(image_input, (str, bytes)):
            img = Image.open(image_input)
        elif isinstance(image_input, np.ndarray):
            if image_input.dtype != np.uint8:
                # Rescale if float [0, 1]
                if image_input.max() <= 1.0:
                    image_input = (image_input * 255).astype(np.uint8)
                else:
                    image_input = image_input.astype(np.uint8)
            img = Image.fromarray(image_input)
        elif isinstance(image_input, Image.Image):
            img = image_input
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        if self.in_channels == 1:
            img = img.convert("L")
        else:
            img = img.convert("RGB")

        tensor = self.eval_transforms(img)
        return tensor.unsqueeze(0)  # Add batch dimension: (1, C, H, W)
