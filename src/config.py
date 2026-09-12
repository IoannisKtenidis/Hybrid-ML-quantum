"""Configuration module for HQ-MedVision.

Defines typed dataclasses for training hyperparameters, model architecture,
quantum circuit settings, and filesystem paths.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class PathConfig:
    """Project directory and file paths."""
    root_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = field(init=False)
    raw_dir: Path = field(init=False)
    processed_dir: Path = field(init=False)
    checkpoint_dir: Path = field(init=False)
    docs_dir: Path = field(init=False)

    def __post_init__(self):
        self.data_dir = self.root_dir / "data"
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.checkpoint_dir = self.root_dir / "checkpoints"
        self.docs_dir = self.root_dir / "docs"

        # Ensure essential directories exist
        for directory in [self.data_dir, self.raw_dir, self.processed_dir, self.checkpoint_dir]:
            directory.mkdir(parents=True, exist_ok=True)


@dataclass
class QuantumConfig:
    """Quantum circuit architecture parameters."""
    n_qubits: int = 4
    q_depth: int = 2
    feature_map_type: str = "angle"  # Options: 'angle', 'zz', 'amplitude'
    ansatz_type: str = "strongly_entangling"  # Options: 'strongly_entangling', 'real_amplitudes', 'qcnn'
    backend: str = "default.qubit"  # Options: 'default.qubit', 'lightning.qubit'
    diff_method: str = "best"  # PennyLane differentiation method ('parameter-shift', 'adjoint', 'backprop')
    measurement: str = "expval_z"  # Expectation value of Pauli-Z on all qubits


@dataclass
class ModelConfig:
    """Classical backbone and hybrid model architecture configuration."""
    backbone: str = "custom_conv"  # Options: 'custom_conv', 'resnet18'
    pretrained: bool = False
    in_channels: int = 1  # Grayscale MRI images (1 channel), or 3 for RGB
    image_size: int = 128  # Resized dimensions (H, W)
    num_classes: int = 2  # Binary: 0=Healthy/No Tumor, 1=Tumor
    dropout: float = 0.2
    quantum: QuantumConfig = field(default_factory=QuantumConfig)


@dataclass
class TrainingConfig:
    """Optimization and training hyperparameters."""
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 0  # 0 is most reliable on Windows
    val_split: float = 0.15
    test_split: float = 0.15


@dataclass
class AppConfig:
    """Master application configuration bundle."""
    paths: PathConfig = field(default_factory=PathConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load overrides from environment variables if present."""
        cfg = cls()
        if os.getenv("DEVICE"):
            cfg.training.device = os.environ["DEVICE"]
        if os.getenv("QUANTUM_BACKEND"):
            cfg.quantum.backend = os.environ["QUANTUM_BACKEND"]
        if os.getenv("DEFAULT_N_QUBITS"):
            cfg.quantum.n_qubits = int(os.environ["DEFAULT_N_QUBITS"])
        if os.getenv("DEFAULT_EPOCHS"):
            cfg.training.epochs = int(os.environ["DEFAULT_EPOCHS"])
        return cfg
