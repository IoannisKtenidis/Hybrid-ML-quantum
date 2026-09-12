"""Evaluation and Benchmarking Script for HQ-MedVision.

Loads trained checkpoints and evaluates diagnostic metrics, ROC curves,
and confusion matrices on the test dataset.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.dataset import get_dataloaders
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.visualizer import plot_confusion_matrix, plot_roc_curve
from src.models.classical_baseline import ClassicalCNN
from src.models.hybrid_qnn import HybridQNN


def run_evaluation(args):
    data_dir = Path(args.data_dir)
    ckpt_path = Path(args.checkpoint)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}. Please train a model first using 'scripts/train.py'.")

    # Load dataset
    _, _, test_loader, class_map = get_dataloaders(
        data_dir=data_dir,
        image_size=128,
        in_channels=1,
        batch_size=16,
        num_classes=args.num_classes,
    )

    # Initialize model
    if args.model == "hybrid":
        model = HybridQNN(
            in_channels=1,
            num_classes=args.num_classes,
            n_qubits=args.n_qubits,
            q_depth=args.q_depth,
        )
    else:
        model = ClassicalCNN(
            in_channels=1,
            num_classes=args.num_classes,
            latent_dim=args.n_qubits,
        )

    # Load weights
    checkpoint = torch.load(ckpt_path, map_location=args.device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(args.device)
    model.eval()

    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(args.device)
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    import numpy as np
    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    metrics = compute_classification_metrics(y_true, y_pred, y_prob=y_prob, num_classes=args.num_classes)

    print("\n================ DIAGNOSTIC TEST PERFORMANCE ================")
    for k, v in metrics.to_dict().items():
        if isinstance(v, float):
            print(f"  {k:24s}: {v:.4f}")
        else:
            print(f"  {k:24s}: {v}")
    print("============================================================\n")

    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Confusion matrix
    class_names = [class_map.get(i, f"Class {i}") for i in range(args.num_classes)]
    cm_path = docs_dir / "eval_confusion_matrix.png"
    plot_confusion_matrix(metrics.confusion_mat, class_names=class_names, save_path=cm_path)
    print(f"[+] Confusion matrix saved to: {cm_path}")

    # ROC curve
    if y_prob.ndim == 2 and args.num_classes == 2:
        roc_path = docs_dir / "eval_roc_curve.png"
        plot_roc_curve(y_true, y_prob[:, 1], save_path=roc_path)
        print(f"[+] ROC curve saved to: {roc_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained HQ-MedVision model.")
    parser.add_argument("--model", type=str, default="hybrid", choices=["hybrid", "classical"])
    parser.add_argument("--checkpoint", type=str, default="./checkpoints/best_model.pt")
    parser.add_argument("--data-dir", type=str, default="./data/processed")
    parser.add_argument("--n-qubits", type=int, default=4)
    parser.add_argument("--q-depth", type=int, default=2)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_evaluation(args)
