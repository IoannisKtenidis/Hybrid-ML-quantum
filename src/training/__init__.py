"""Training engines, optimizers, checkpointing, and quantum gradient diagnostics."""

from .barren_plateau import analyze_barren_plateau
from .trainer import Trainer, TrainingHistory

__all__ = ["Trainer", "TrainingHistory", "analyze_barren_plateau"]
