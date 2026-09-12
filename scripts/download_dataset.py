"""Automated Downloader and Curator for Real Brain Tumor MRI Datasets.

Manages the Sartaj Bhuvaji Brain Tumor MRI Dataset (3,264 real clinical scans):
- Classes: Glioma Tumor, Meningioma Tumor, Pituitary Tumor, and No Tumor (Healthy)
- Formats and organizes images into data/raw/ and data/processed/
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET_REPO = "https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet.git"


def clone_real_dataset(raw_dir: Path):
    """Clones the real Sartaj Bhuvaji MRI dataset from GitHub if not already present."""
    target_repo_dir = raw_dir / "brain_tumor_mri"
    if target_repo_dir.exists() and (target_repo_dir / "Training").exists():
        print(f"[+] Real dataset is already cloned at: {target_repo_dir.resolve()}")
        return target_repo_dir

    print(f"[*] Cloning real Brain Tumor MRI Dataset from {DATASET_REPO}...")
    raw_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", DATASET_REPO, str(target_repo_dir)]
    try:
        subprocess.run(cmd, check=True)
        print(f"[+] Successfully cloned real MRI scans into: {target_repo_dir.resolve()}")
    except Exception as e:
        print(f"[-] Failed to clone repository: {e}")
        sys.exit(1)

    return target_repo_dir


def curate_processed_dataset(
    raw_dir: Path,
    processed_dir: Path,
    use_subset: str = "all",  # 'all', 'testing' (394 images), 'training' (2870 images)
):
    """Curates real scans into binary/multi-class folder layout in data/processed."""
    repo_dir = raw_dir / "brain_tumor_mri"
    if not repo_dir.exists():
        repo_dir = clone_real_dataset(raw_dir)

    # Clean existing processed data
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    no_tumor_dir = processed_dir / "no_tumor"
    tumor_dir = processed_dir / "tumor"
    no_tumor_dir.mkdir(exist_ok=True)
    tumor_dir.mkdir(exist_ok=True)

    source_folders = []
    if use_subset in ("all", "testing"):
        source_folders.append(repo_dir / "Testing")
    if use_subset in ("all", "training"):
        source_folders.append(repo_dir / "Training")

    print(f"[*] Curating real clinical MRI scans from {use_subset.upper()} partition...")

    copied_healthy = 0
    copied_tumor = 0

    for split_dir in source_folders:
        # Healthy / No Tumor
        healthy_src = split_dir / "no_tumor"
        if healthy_src.exists():
            for img_file in healthy_src.glob("*.*"):
                if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                    dest = no_tumor_dir / f"{split_dir.name.lower()}_{img_file.name}"
                    shutil.copy2(img_file, dest)
                    copied_healthy += 1

        # Tumor classes: glioma, meningioma, pituitary
        for tumor_type in ["glioma_tumor", "meningioma_tumor", "pituitary_tumor"]:
            tumor_src = split_dir / tumor_type
            if tumor_src.exists():
                for img_file in tumor_src.glob("*.*"):
                    if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        dest = tumor_dir / f"{tumor_type}_{split_dir.name.lower()}_{img_file.name}"
                        shutil.copy2(img_file, dest)
                        copied_tumor += 1

    print("\n[+] Curation Complete!")
    print(f"    - Real Healthy MRI Scans: {copied_healthy}")
    print(f"    - Real Tumor MRI Scans:   {copied_tumor}")
    print(f"    - Total Real Scans in {processed_dir}: {copied_healthy + copied_tumor}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and curate real Brain Tumor MRI dataset.")
    parser.add_argument("--raw-dir", type=str, default="./data/raw", help="Path for raw cloned data")
    parser.add_argument("--processed-dir", type=str, default="./data/processed", help="Path for curated data")
    parser.add_argument(
        "--subset",
        type=str,
        default="all",
        choices=["all", "testing", "training"],
        help="Use 'all' (3,264 scans), 'testing' (394 scans for fast simulation), or 'training' (2,870 scans)",
    )
    args = parser.parse_args()

    curate_processed_dataset(
        raw_dir=Path(args.raw_dir),
        processed_dir=Path(args.processed_dir),
        use_subset=args.subset,
    )
