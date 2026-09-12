"""Comparative Benchmarking Suite for Quantum & Classical Models on Real Brain MRI Data.

Trains and evaluates:
1. Custom Data Re-Uploading QNN (Pérez-Salinas et al.)
2. Custom Hierarchical QCNN (Cong, Choi, Lukin)
3. Hybrid QNN (Strongly Entangling Ansatz)
4. Classical CNN Baseline
5. Quantum Kernel Support Vector Machine (QSVM)

Generates a publication-grade markdown comparison table and summary charts.
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.custom_qml.data_reuploading import DataReuploadingQNN
from src.custom_qml.hierarchical_qcnn import HierarchicalQCNNModel
from src.data.dataset import get_dataloaders
from src.evaluation.metrics import compute_classification_metrics
from src.models.classical_baseline import ClassicalCNN
from src.models.hybrid_qnn import HybridQNN
from src.models.qsvm import QuantumSVMClassifier
from src.training.trainer import Trainer


def evaluate_torch_model(model: nn.Module, test_loader, device: str) -> dict:
    """Evaluates a PyTorch model on the test dataloader."""
    model.eval()
    all_preds, all_targets, all_probs = [], [], []
    t0 = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    infer_time = time.time() - t0
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob=y_prob, num_classes=2)
    m_dict = metrics.to_dict()
    m_dict["infer_time_sec"] = infer_time
    return m_dict


def run_full_benchmark(args):
    data_dir = Path(args.data_dir)
    print(f"[*] Loading real clinical MRI dataset from: {data_dir.resolve()}...")

    train_loader, val_loader, test_loader, class_map = get_dataloaders(
        data_dir=data_dir,
        image_size=args.image_size,
        in_channels=1,
        batch_size=args.batch_size,
        num_classes=2,
        seed=args.seed,
    )
    print(f"[+] Loaded {len(train_loader.dataset)} Train, {len(val_loader.dataset)} Val, {len(test_loader.dataset)} Test samples.")

    device = args.device
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results = []

    # --------------------------------------------------------------------------
    # 1. Custom Data Re-Uploading QNN (Pérez-Salinas)
    # --------------------------------------------------------------------------
    print("\n[1/5] Evaluating Custom Data Re-Uploading QNN...")
    t0 = time.time()
    m1 = DataReuploadingQNN(
        in_channels=1,
        num_classes=2,
        n_qubits=args.n_qubits,
        n_layers=args.reupload_layers,
    ).to(device)
    params_m1 = sum(p.numel() for p in m1.parameters() if p.requires_grad)

    ckpt_m1 = ckpt_dir / "best_data_reuploading.pt"
    train_time_m1 = 0.0
    if args.eval_only and ckpt_m1.exists():
        print(f"  -> Loading saved checkpoint: {ckpt_m1.name}")
        m1.load_state_dict(torch.load(ckpt_m1, map_location=device)["model_state_dict"])
    else:
        trainer_m1 = Trainer(
            m1, train_loader, val_loader, device=device,
            checkpoint_dir=ckpt_dir, early_stopping_patience=args.patience,
        )
        trainer_m1.best_checkpoint_path = ckpt_m1
        trainer_m1.fit(epochs=args.epochs)
        train_time_m1 = time.time() - t0
    eval_m1 = evaluate_torch_model(m1, test_loader, device=device)

    results.append({
        "Model": "Custom Data Re-Uploading QNN",
        "Type": "Custom QML (Perez-Salinas)",
        "Parameters": params_m1,
        "Accuracy (%)": eval_m1["accuracy"] * 100,
        "Sensitivity (%)": eval_m1["recall (sensitivity)"] * 100,
        "Specificity (%)": eval_m1["specificity"] * 100,
        "F1-Score": eval_m1["f1_score"],
        "ROC-AUC": eval_m1["roc_auc"] if eval_m1["roc_auc"] else 0.0,
        "Train Time (s)": round(train_time_m1, 1),
    })

    # --------------------------------------------------------------------------
    # 2. Custom Hierarchical QCNN (Cong et al.)
    # --------------------------------------------------------------------------
    print("\n[2/5] Evaluating Custom Hierarchical QCNN (Cong, Choi, Lukin)...")
    t0 = time.time()
    m2 = HierarchicalQCNNModel(
        in_channels=1,
        num_classes=2,
    ).to(device)
    params_m2 = sum(p.numel() for p in m2.parameters() if p.requires_grad)

    ckpt_m2 = ckpt_dir / "best_hierarchical_qcnn.pt"
    train_time_m2 = 0.0
    if args.eval_only and ckpt_m2.exists():
        print(f"  -> Loading saved checkpoint: {ckpt_m2.name}")
        m2.load_state_dict(torch.load(ckpt_m2, map_location=device)["model_state_dict"])
    else:
        trainer_m2 = Trainer(
            m2, train_loader, val_loader, device=device,
            checkpoint_dir=ckpt_dir, early_stopping_patience=args.patience,
        )
        trainer_m2.best_checkpoint_path = ckpt_m2
        trainer_m2.fit(epochs=args.epochs)
        train_time_m2 = time.time() - t0
    eval_m2 = evaluate_torch_model(m2, test_loader, device=device)

    results.append({
        "Model": "Custom Hierarchical QCNN",
        "Type": "Custom QML (Cong et al.)",
        "Parameters": params_m2,
        "Accuracy (%)": eval_m2["accuracy"] * 100,
        "Sensitivity (%)": eval_m2["recall (sensitivity)"] * 100,
        "Specificity (%)": eval_m2["specificity"] * 100,
        "F1-Score": eval_m2["f1_score"],
        "ROC-AUC": eval_m2["roc_auc"] if eval_m2["roc_auc"] else 0.0,
        "Train Time (s)": round(train_time_m2, 1),
    })

    # --------------------------------------------------------------------------
    # 3. Hybrid QNN (Strongly Entangling Layers)
    # --------------------------------------------------------------------------
    print("\n[3/5] Evaluating Hybrid QNN (Strongly Entangling Ansatz)...")
    t0 = time.time()
    m3 = HybridQNN(
        in_channels=1,
        num_classes=2,
        n_qubits=args.n_qubits,
        q_depth=args.q_depth,
    ).to(device)
    params_m3 = sum(p.numel() for p in m3.parameters() if p.requires_grad)

    ckpt_m3 = ckpt_dir / "best_hybrid_qnn.pt"
    train_time_m3 = 0.0
    if args.eval_only and ckpt_m3.exists():
        print(f"  -> Loading saved checkpoint: {ckpt_m3.name}")
        m3.load_state_dict(torch.load(ckpt_m3, map_location=device)["model_state_dict"])
    else:
        trainer_m3 = Trainer(
            m3, train_loader, val_loader, device=device,
            checkpoint_dir=ckpt_dir, early_stopping_patience=args.patience,
        )
        trainer_m3.best_checkpoint_path = ckpt_m3
        trainer_m3.fit(epochs=args.epochs)
        train_time_m3 = time.time() - t0
    eval_m3 = evaluate_torch_model(m3, test_loader, device=device)

    results.append({
        "Model": "Hybrid QNN (Strongly Entangling)",
        "Type": "Variational PQC",
        "Parameters": params_m3,
        "Accuracy (%)": eval_m3["accuracy"] * 100,
        "Sensitivity (%)": eval_m3["recall (sensitivity)"] * 100,
        "Specificity (%)": eval_m3["specificity"] * 100,
        "F1-Score": eval_m3["f1_score"],
        "ROC-AUC": eval_m3["roc_auc"] if eval_m3["roc_auc"] else 0.0,
        "Train Time (s)": round(train_time_m3, 1),
    })

    # --------------------------------------------------------------------------
    # 4. Pure Classical CNN Baseline
    # --------------------------------------------------------------------------
    print("\n[4/5] Evaluating Classical CNN Baseline...")
    t0 = time.time()
    m4 = ClassicalCNN(
        in_channels=1,
        num_classes=2,
        latent_dim=args.n_qubits,
    ).to(device)
    params_m4 = sum(p.numel() for p in m4.parameters() if p.requires_grad)

    ckpt_m4 = ckpt_dir / "best_classical_cnn.pt"
    train_time_m4 = 0.0
    if args.eval_only and ckpt_m4.exists():
        print(f"  -> Loading saved checkpoint: {ckpt_m4.name}")
        m4.load_state_dict(torch.load(ckpt_m4, map_location=device)["model_state_dict"])
    else:
        trainer_m4 = Trainer(
            m4, train_loader, val_loader, device=device,
            checkpoint_dir=ckpt_dir, early_stopping_patience=args.patience,
        )
        trainer_m4.best_checkpoint_path = ckpt_m4
        trainer_m4.fit(epochs=args.epochs)
        train_time_m4 = time.time() - t0
    eval_m4 = evaluate_torch_model(m4, test_loader, device=device)

    results.append({
        "Model": "Classical CNN Baseline",
        "Type": "Pure Classical Deep Net",
        "Parameters": params_m4,
        "Accuracy (%)": eval_m4["accuracy"] * 100,
        "Sensitivity (%)": eval_m4["recall (sensitivity)"] * 100,
        "Specificity (%)": eval_m4["specificity"] * 100,
        "F1-Score": eval_m4["f1_score"],
        "ROC-AUC": eval_m4["roc_auc"] if eval_m4["roc_auc"] else 0.0,
        "Train Time (s)": round(train_time_m4, 1),
    })

    # --------------------------------------------------------------------------
    # 5. Quantum Kernel SVM (QSVM)
    # --------------------------------------------------------------------------
    print("\n[5/5] Evaluating Quantum Kernel Support Vector Machine (QSVM)...")
    t0 = time.time()
    from src.models.backbone import get_backbone
    feature_extractor = get_backbone("custom_conv", in_channels=1, latent_dim=args.n_qubits).to(device)
    qsvm = QuantumSVMClassifier(n_qubits=args.n_qubits, feature_map_type="angle", C=1.0)

    # Subsample for QSVM matrix evaluation speed if dataset is very large
    X_train, y_train = qsvm.extract_features(feature_extractor, train_loader, device=device)
    X_test, y_test = qsvm.extract_features(feature_extractor, test_loader, device=device)

    # Use first 150 training samples for quantum Gram matrix to maintain interactive speed
    n_qsvm = min(150, len(X_train))
    n_qsvm_test = min(50, len(X_test))
    qsvm.fit(X_train[:n_qsvm], y_train[:n_qsvm])
    y_pred_qsvm = qsvm.predict(X_test[:n_qsvm_test])
    y_prob_qsvm = qsvm.predict_proba(X_test[:n_qsvm_test])
    metrics_qsvm = compute_classification_metrics(y_test[:n_qsvm_test], y_pred_qsvm, y_prob=y_prob_qsvm, num_classes=2)
    eval_qsvm = metrics_qsvm.to_dict()
    train_time_m5 = time.time() - t0

    results.append({
        "Model": "Quantum Kernel SVM (QSVM)",
        "Type": "Fidelity RKHS Kernel",
        "Parameters": n_qsvm,  # Dual variables
        "Accuracy (%)": eval_qsvm["accuracy"] * 100,
        "Sensitivity (%)": eval_qsvm["recall (sensitivity)"] * 100,
        "Specificity (%)": eval_qsvm["specificity"] * 100,
        "F1-Score": eval_qsvm["f1_score"],
        "ROC-AUC": eval_qsvm["roc_auc"] if eval_qsvm["roc_auc"] else 0.0,
        "Train Time (s)": round(train_time_m5, 1),
    })

    # Summary Table
    df = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("                    HQ-MEDVISION MULTI-MODEL BENCHMARK RESULTS")
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90 + "\n")

    # Save to Markdown file
    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    table_path = docs_dir / "MODEL_COMPARISON_BENCHMARK.md"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write("# HQ-MedVision: Multi-Model Benchmark Comparison\n\n")
        f.write(f"Evaluated on Real Sartaj Bhuvaji Brain Tumor MRI Dataset ({len(test_loader.dataset)} test samples).\n\n")
        try:
            f.write(df.to_markdown(index=False))
        except Exception:
            f.write(df.to_string(index=False))
        f.write("\n")
    print(f"[+] Comparison table written to: {table_path}")

    # Visual Plot
    fig, ax = plt.subplots(figsize=(10, 5))
    bar_width = 0.35
    indices = np.arange(len(df))

    ax.bar(indices - bar_width/2, df["Accuracy (%)"], bar_width, label="Accuracy (%)", color="#3498db")
    ax.bar(indices + bar_width/2, df["Sensitivity (%)"], bar_width, label="Sensitivity / Recall (%)", color="#2ecc71")

    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.set_title("HQ-MedVision: Comparative Performance Across All QML Architectures", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(indices)
    ax.set_xticklabels(df["Model"], rotation=15, ha="right", fontsize=9)
    ax.set_ylim(0, 110)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()

    plot_path = docs_dir / "model_comparison_benchmark.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[+] Comparative plot saved to: {plot_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full comparative benchmark across all QML models.")
    parser.add_argument("--data-dir", type=str, default="./data/processed")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-qubits", type=int, default=4)
    parser.add_argument("--q-depth", type=int, default=2)
    parser.add_argument("--reupload-layers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--eval-only", action="store_true", help="Load existing checkpoints instead of retraining")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    run_full_benchmark(args)
