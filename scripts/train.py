"""Master CLI Retraining Engine for HQ-MedVision.

Allows the user to train and fine-tune Classical CNNs, Hybrid Quantum QNNs,
and Quantum Kernel SVMs on custom or synthetic MRI datasets.
"""

import argparse
import sys
from pathlib import Path

import torch

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.custom_qml.data_reuploading import DataReuploadingQNN
from src.custom_qml.hierarchical_qcnn import HierarchicalQCNNModel
from src.data.dataset import get_dataloaders
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.visualizer import plot_confusion_matrix, plot_training_curves
from src.models.classical_baseline import ClassicalCNN
from src.models.hybrid_qnn import HybridQNN
from src.models.qsvm import QuantumSVMClassifier
from src.training.trainer import Trainer


def train_model(args):
    """Executes model training based on command line arguments."""
    data_dir = Path(args.data_dir)

    if not data_dir.exists() or not any(data_dir.iterdir()):
        print(f"[!] Data directory '{data_dir}' is empty or not found.")
        print("[*] Generating synthetic MRI dataset automatically for immediate training...")
        from scripts.generate_synthetic_data import generate_synthetic_dataset
        generate_synthetic_dataset(data_dir, num_samples_per_class=args.samples_per_class, size=args.image_size)

    # 1. Load Data
    print(f"\n[*] Loading MRI dataset from: {data_dir.resolve()}...")
    train_loader, val_loader, test_loader, class_map = get_dataloaders(
        data_dir=data_dir,
        image_size=args.image_size,
        in_channels=1,
        batch_size=args.batch_size,
        num_classes=args.num_classes,
        seed=args.seed,
    )
    print(f"[+] Data loaded: {len(train_loader.dataset)} Train, {len(val_loader.dataset)} Val, {len(test_loader.dataset)} Test samples.")
    print(f"[+] Class mapping: {class_map}")

    device = args.device
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_path = checkpoint_dir / args.save_name

    # --------------------------------------------------------------------------
    # Model Choice 1: Quantum Kernel SVM
    # --------------------------------------------------------------------------
    if args.model.lower() == "qsvm":
        print("\n[*] Initializing Quantum Support Vector Machine (QSVM)...")
        from src.models.backbone import get_backbone
        feature_extractor = get_backbone("custom_conv", in_channels=1, latent_dim=args.n_qubits).to(device)

        qsvm = QuantumSVMClassifier(
            n_qubits=args.n_qubits,
            feature_map_type=args.feature_map,
            C=args.svm_c,
        )

        print("[*] Extracting latent representations from images...")
        X_train, y_train = qsvm.extract_features(feature_extractor, train_loader, device=device)
        X_test, y_test = qsvm.extract_features(feature_extractor, test_loader, device=device)

        print(f"[*] Computing Fidelity Quantum Gram Matrix for {len(X_train)} samples...")
        qsvm.fit(X_train, y_train)

        print("[*] Evaluating QSVM on test partition...")
        y_pred = qsvm.predict(X_test)
        y_prob = qsvm.predict_proba(X_test)

        metrics = compute_classification_metrics(y_test, y_pred, y_prob=y_prob, num_classes=args.num_classes)
        print("\n================ QSVM TEST RESULTS ================")
        for k, v in metrics.to_dict().items():
            print(f"  {k:22s}: {v}")
        print("===================================================\n")
        return

    # --------------------------------------------------------------------------
    # Model Choice 2: Hybrid QNN or Classical CNN
    # --------------------------------------------------------------------------
    if args.model.lower() == "hybrid":
        print(f"\n[*] Initializing Hybrid Quantum-Classical QNN ({args.n_qubits} qubits, depth {args.q_depth})...")
        model = HybridQNN(
            in_channels=1,
            num_classes=args.num_classes,
            n_qubits=args.n_qubits,
            q_depth=args.q_depth,
            backbone_name=args.backbone,
            feature_map_type=args.feature_map,
            ansatz_type=args.ansatz,
            backend=args.quantum_backend,
        )
    elif args.model.lower() in ("reupload", "data_reuploading"):
        print(f"\n[*] Initializing Custom Data Re-Uploading QNN ({args.n_qubits} qubits, {args.reupload_layers} layers)...")
        model = DataReuploadingQNN(
            in_channels=1,
            num_classes=args.num_classes,
            n_qubits=args.n_qubits,
            n_layers=args.reupload_layers,
            backbone_name=args.backbone,
            backend=args.quantum_backend,
        )
    elif args.model.lower() in ("qcnn", "hierarchical_qcnn"):
        print("\n[*] Initializing Custom Hierarchical QCNN (Cong et al.)...")
        model = HierarchicalQCNNModel(
            in_channels=1,
            num_classes=args.num_classes,
            backbone_name=args.backbone,
            backend=args.quantum_backend,
        )
    else:
        print(f"\n[*] Initializing Classical CNN Baseline ({args.backbone})...")
        model = ClassicalCNN(
            in_channels=1,
            num_classes=args.num_classes,
            latent_dim=args.n_qubits,
            backbone_name=args.backbone,
        )

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[+] Total trainable parameters: {total_params:,}")

    # Training
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        checkpoint_dir=checkpoint_dir,
        early_stopping_patience=args.patience,
    )
    # Set custom checkpoint save path
    trainer.best_checkpoint_path = save_path

    history = trainer.fit(epochs=args.epochs)

    # Plot & Save curves
    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    curve_plot_path = docs_dir / f"{args.model}_training_curves.png"
    plot_training_curves(
        history.train_loss,
        history.val_loss,
        history.train_acc,
        history.val_acc,
        title=f"HQ-MedVision ({args.model.upper()}) Training Trajectory",
        save_path=curve_plot_path,
    )
    print(f"[+] Saved training trajectory curves to: {curve_plot_path}")

    # Final Evaluation on Test Set
    print("\n[*] Evaluating best model checkpoint on unseen Test Set...")
    model.eval()
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    import numpy as np
    metrics = compute_classification_metrics(
        y_true=np.array(all_targets),
        y_pred=np.array(all_preds),
        y_prob=np.array(all_probs),
        num_classes=args.num_classes,
    )

    print("\n================ FINAL TEST EVALUATION ================")
    for k, v in metrics.to_dict().items():
        if isinstance(v, float):
            print(f"  {k:24s}: {v:.4f}")
        else:
            print(f"  {k:24s}: {v}")
    print("=======================================================\n")

    # Confusion matrix plot
    class_names = [class_map.get(i, f"Class {i}") for i in range(args.num_classes)]
    cm_path = docs_dir / f"{args.model}_confusion_matrix.png"
    plot_confusion_matrix(metrics.confusion_mat, class_names=class_names, save_path=cm_path)
    print(f"[+] Saved Confusion Matrix to: {cm_path}")
    print(f"[+] Trained weights saved at: {save_path.resolve()}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Retrain HQ-MedVision Models.")
    parser.add_argument("--model", type=str, default="hybrid", choices=["hybrid", "classical", "qsvm", "reupload", "qcnn"], help="Model architecture")
    parser.add_argument("--data-dir", type=str, default="./data/processed", help="Path to MRI dataset folder")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--n-qubits", type=int, default=4, help="Number of quantum wires / latent dim")
    parser.add_argument("--q-depth", type=int, default=2, help="PQC circuit ansatz depth")
    parser.add_argument("--reupload-layers", type=int, default=2, help="Data re-uploading layer repetitions")
    parser.add_argument("--ansatz", type=str, default="strongly_entangling", choices=["strongly_entangling", "real_amplitudes", "qcnn"])
    parser.add_argument("--feature-map", type=str, default="angle", choices=["angle", "zz", "amplitude"])
    parser.add_argument("--backbone", type=str, default="custom_conv", choices=["custom_conv", "resnet18"])
    parser.add_argument("--quantum-backend", type=str, default="default.qubit")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint-dir", type=str, default="./checkpoints")
    parser.add_argument("--save-name", type=str, default="best_model.pt")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--samples-per-class", type=int, default=50, help="Samples to generate if data dir empty")
    parser.add_argument("--svm-c", type=float, default=1.0, help="Regularization C parameter for QSVM")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    train_model(args)
