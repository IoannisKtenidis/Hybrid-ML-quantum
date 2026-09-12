"""Synthetic Anatomical Brain MRI Generator.

Generates realistic 2D axial Brain MRI slices with simulated anatomical structures:
- Cranial skull contour (hyperintense bone ring)
- Brain parenchyma (mid-intensity tissue with bilateral symmetry)
- Lateral ventricles (hypointense cerebrospinal fluid)
- Pathological hyperintense/ring-enhancing lesions (for Tumor class)
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def generate_single_mri(
    is_tumor: bool,
    size: int = 128,
    seed: int = None,
) -> np.ndarray:
    """Renders a single synthetic axial brain MRI slice."""
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    # Coordinate grids centered at 0
    y, x = np.ogrid[-size//2:size//2, -size//2:size//2]
    # Elliptical skull boundary
    a = size * 0.40
    b = size * 0.46
    dist_sq = (x / a) ** 2 + (y / b) ** 2

    # Canvas initialized to background black (air ~0)
    canvas = np.zeros((size, size), dtype=np.float32)

    # 1. Skull ring (bright bone margin)
    skull_mask = (dist_sq <= 1.0) & (dist_sq > 0.88)
    canvas[skull_mask] = np.random.uniform(0.7, 0.9, size=np.sum(skull_mask))

    # 2. Brain Parenchyma (cortex + white/gray matter)
    brain_mask = dist_sq <= 0.88
    # Add bilateral texture
    noise = np.random.normal(0.45, 0.05, (size, size))
    # Enforce rough bilateral symmetry
    symmetric_noise = (noise + np.fliplr(noise)) / 2.0
    smooth_tissue = gaussian_filter(symmetric_noise, sigma=2.0)
    canvas[brain_mask] = smooth_tissue[brain_mask]

    # 3. Lateral Ventricles (dark butterfly-shaped cavities in center)
    left_ventricle = ((x + size * 0.08) ** 2 / (size * 0.05) ** 2) + (y ** 2 / (size * 0.16) ** 2) < 1.0
    right_ventricle = ((x - size * 0.08) ** 2 / (size * 0.05) ** 2) + (y ** 2 / (size * 0.16) ** 2) < 1.0
    ventricles = (left_ventricle | right_ventricle) & brain_mask
    canvas[ventricles] = np.random.uniform(0.12, 0.20, size=np.sum(ventricles))

    # 4. Pathological Lesion / Tumor (if is_tumor is True)
    if is_tumor:
        # Pick a location inside the brain, avoiding extreme edges
        angle = np.random.uniform(0, 2 * np.pi)
        r = np.random.uniform(size * 0.1, size * 0.25)
        tx = int(r * np.cos(angle))
        ty = int(r * np.sin(angle))
        radius = np.random.uniform(size * 0.08, size * 0.15)

        tumor_dist_sq = (x - tx) ** 2 + (y - ty) ** 2
        tumor_mask = (tumor_dist_sq <= radius ** 2) & brain_mask

        # Hyperintense core with edema rim
        lesion_intensity = np.random.uniform(0.85, 1.0, size=np.sum(tumor_mask))
        canvas[tumor_mask] = np.maximum(canvas[tumor_mask], lesion_intensity)

        # Surrounding vasogenic edema
        edema_mask = (tumor_dist_sq <= (radius * 1.5) ** 2) & (~tumor_mask) & brain_mask
        canvas[edema_mask] = np.maximum(canvas[edema_mask], 0.65)

    # Smooth full image slightly to simulate MRI point-spread function (PSF)
    canvas = gaussian_filter(canvas, sigma=0.8)

    # Scale to 8-bit [0, 255]
    canvas = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    return canvas


def generate_synthetic_dataset(
    output_dir: Path,
    num_samples_per_class: int = 50,
    size: int = 128,
    seed: int = 42,
):
    """Generates and writes synthetic MRI dataset to disk in standard class subfolders."""
    output_dir.mkdir(parents=True, exist_ok=True)
    healthy_dir = output_dir / "no_tumor"
    tumor_dir = output_dir / "tumor"

    healthy_dir.mkdir(parents=True, exist_ok=True)
    tumor_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] Generating {num_samples_per_class} healthy and {num_samples_per_class} tumor scans...")

    for i in range(num_samples_per_class):
        # Healthy scan
        img_healthy = generate_single_mri(is_tumor=False, size=size, seed=seed + i)
        Image.fromarray(img_healthy).save(healthy_dir / f"healthy_scan_{i:04d}.png")

        # Tumor scan
        img_tumor = generate_single_mri(is_tumor=True, size=size, seed=seed + 10000 + i)
        Image.fromarray(img_tumor).save(tumor_dir / f"tumor_scan_{i:04d}.png")

    print(f"[+] Dataset successfully generated at: {output_dir}")
    print(f"    - Healthy scans: {len(list(healthy_dir.glob('*.png')))}")
    print(f"    - Tumor scans:   {len(list(tumor_dir.glob('*.png')))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic Brain MRI dataset.")
    parser.add_argument("--output-dir", type=str, default="./data/processed", help="Target output directory")
    parser.add_argument("--num-samples", type=int, default=60, help="Number of samples per class")
    parser.add_argument("--size", type=int, default=128, help="Image dimension (NxN)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    generate_synthetic_dataset(
        output_dir=Path(args.output_dir),
        num_samples_per_class=args.num_samples,
        size=args.size,
        seed=args.seed,
    )
