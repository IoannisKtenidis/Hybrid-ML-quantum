"""Publication-ready plotting and visualization routines for Quantum Medical ML."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, roc_curve


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    title: str = "Confusion Matrix - HQ-MedVision",
    save_path: Path | None = None,
):
    """Renders a styled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Diagnosis", fontsize=11)
    ax.set_ylabel("True Pathological Label", fontsize=11)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        return fig


def plot_training_curves(
    train_losses: list[float],
    val_losses: list[float],
    train_accs: list[float],
    val_accs: list[float],
    title: str = "HQ-MedVision Training Progress",
    save_path: Path | None = None,
):
    """Plots cross-entropy loss and accuracy trajectories side-by-side."""
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss plot
    ax1.plot(epochs, train_losses, "b-o", label="Train Loss", linewidth=2)
    ax1.plot(epochs, val_losses, "r--s", label="Val Loss", linewidth=2)
    ax1.set_title("Cross-Entropy Loss Trajectory", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()

    # Accuracy plot
    ax2.plot(epochs, train_accs, "b-o", label="Train Accuracy", linewidth=2)
    ax2.plot(epochs, val_accs, "g--^", label="Val Accuracy", linewidth=2)
    ax2.set_title("Classification Accuracy (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()

    plt.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    title: str = "Receiver Operating Characteristic (ROC)",
    save_path: Path | None = None,
):
    """Plots ROC curve and prints Area Under Curve (AUC)."""
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="darkorange", lw=2.5, label=f"HQ-MedVision ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random Chance")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        return fig


def plot_barren_plateau(
    results: dict[int, list[float]],
    qubit_range: list[int],
    title: str = "Barren Plateau Analysis: Gradient Variance vs Qubit Count",
    save_path: Path | None = None,
):
    """Plots log10 of gradient variance Var[∂⟨O⟩/∂θ] against number of qubits."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for depth, variances in results.items():
        ax.plot(qubit_range, np.log10(variances), marker="o", label=f"Circuit Depth L={depth}")

    ax.set_xlabel("Number of Qubits (n)", fontsize=11)
    ax.set_ylabel(r"$\log_{10}(\mathrm{Var}[\partial_\theta \langle O \rangle])$", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
    else:
        return fig
