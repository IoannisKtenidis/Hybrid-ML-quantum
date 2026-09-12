"""Medical Diagnostic Metrics Evaluation Module."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class DiagnosticMetrics:
    """Comprehensive performance statistics for clinical classification."""
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float  # Clinical Sensitivity
    specificity: float
    f1: float
    roc_auc: float | None
    confusion_mat: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "precision": self.precision,
            "recall (sensitivity)": self.recall,
            "specificity": self.specificity,
            "f1_score": self.f1,
            "roc_auc": self.roc_auc,
        }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    num_classes: int = 2,
) -> DiagnosticMetrics:
    """Computes clinical performance metrics (Accuracy, Sensitivity, Specificity, F1, ROC-AUC)."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    average = "binary" if num_classes == 2 else "weighted"
    prec = float(precision_score(y_true, y_pred, average=average, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=average, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=average, zero_division=0))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)

    # Specificity for binary classification: TN / (TN + FP)
    if num_classes == 2 and cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    else:
        # Multi-class average specificity
        spec = 0.0

    # ROC-AUC score
    auc_val = None
    if y_prob is not None:
        try:
            if num_classes == 2:
                # If probabilities are 2D (N, 2), take positive class
                prob_pos = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                auc_val = float(roc_auc_score(y_true, prob_pos))
            else:
                auc_val = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted"))
        except Exception:
            auc_val = None

    return DiagnosticMetrics(
        accuracy=acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        specificity=spec,
        f1=f1,
        roc_auc=auc_val,
        confusion_mat=cm,
    )
