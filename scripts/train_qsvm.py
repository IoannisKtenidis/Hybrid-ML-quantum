"""Train and save a Quantum Kernel Support Vector Machine (QSVM) checkpoint.

Extracts deep MRI features from the trained backbone, computes the quantum
state fidelity Gram matrix K_ij = |<ψ(x_i)|ψ(x_j)>|², fits an SVM with
precomputed quantum kernel, and saves the weights to checkpoints/best_qsvm.pt.
"""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pickle

import numpy as np
import torch

from src.data.dataset import get_dataloaders
from src.models.backbone import get_backbone
from src.models.qsvm import QuantumSVMClassifier


def extract_subset_features(model, dataloader, device, max_samples=80):
    model.eval()
    features = []
    labels = []
    count = 0
    with torch.no_grad():
        for imgs, lbls in dataloader:
            imgs = imgs.to(device)
            feats = model(imgs)
            features.append(feats.cpu().numpy())
            labels.append(lbls.numpy())
            count += len(lbls)
            if count >= max_samples:
                break
    X = np.concatenate(features, axis=0)[:max_samples]
    y = np.concatenate(labels, axis=0)[:max_samples]
    return X, y


def main():
    print("[*] Training and serializing Quantum Kernel SVM (QSVM)...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_qubits = 4

    # 1. Load trained backbone
    feature_extractor = get_backbone("custom_conv", in_channels=1, latent_dim=n_qubits).to(device)
    ckpt_path = ROOT_DIR / "checkpoints" / "best_hybrid_qnn.pt"
    if not ckpt_path.exists():
        ckpt_path = ROOT_DIR / "checkpoints" / "best_model.pt"

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        sd = ckpt.get("model_state_dict", ckpt)
        bb_sd = {k.replace("backbone.", ""): v for k, v in sd.items() if k.startswith("backbone.")}
        if bb_sd:
            feature_extractor.load_state_dict(bb_sd, strict=False)
            print(f"[+] Loaded trained backbone weights from {ckpt_path.name}", flush=True)
    feature_extractor.eval()

    # 2. Get dataloaders
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        data_dir=ROOT_DIR / "data" / "processed",
        image_size=128,
        in_channels=1,
        batch_size=16,
        num_classes=2,
        seed=42,
    )

    # 3. Extract subset features
    n_train = 80
    n_test = 40
    print(f"[*] Extracting features for {n_train} train and {n_test} test samples...", flush=True)
    X_train, y_train = extract_subset_features(feature_extractor, train_loader, device, max_samples=n_train)
    X_test, y_test = extract_subset_features(feature_extractor, test_loader, device, max_samples=n_test)

    # 4. Fit QSVM
    qsvm = QuantumSVMClassifier(n_qubits=n_qubits, feature_map_type="angle", C=1.0)
    print(f"[*] Computing Quantum Fidelity Gram Matrix ({n_train}x{n_train})...", flush=True)
    qsvm.fit(X_train, y_train)

    print(f"[*] Evaluating on {n_test} test samples...", flush=True)
    y_pred = qsvm.predict(X_test)
    acc = float(np.mean(y_pred == y_test)) * 100.0
    print(f"[+] QSVM Test Accuracy: {acc:.2f}%", flush=True)

    # 5. Save checkpoint
    out_dir = ROOT_DIR / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "best_qsvm.pt"

    checkpoint_data = {
        "svm": qsvm.svm,
        "X_train_features": qsvm.X_train_features,
        "n_qubits": n_qubits,
        "feature_map_type": "angle",
        "test_acc": acc,
        "backbone_state_dict": feature_extractor.state_dict(),
    }

    with open(out_file, "wb") as f:
        pickle.dump(checkpoint_data, f)

    print(f"[+] Saved QSVM checkpoint to: {out_file} ({out_file.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
