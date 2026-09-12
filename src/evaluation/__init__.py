"""Evaluation metrics, diagnostic benchmarks, and visualization utilities."""

from .metrics import DiagnosticMetrics, compute_classification_metrics
from .visualizer import (
    plot_barren_plateau,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_training_curves,
)

__all__ = [
    "compute_classification_metrics",
    "DiagnosticMetrics",
    "plot_confusion_matrix",
    "plot_training_curves",
    "plot_roc_curve",
    "plot_barren_plateau",
]
