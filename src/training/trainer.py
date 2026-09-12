"""Modular Training Engine with Checkpointing, Schedulers, and Early Stopping."""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class TrainingHistory:
    """Stores epoch-by-epoch loss and metric trajectories."""
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    learning_rates: list[float] = field(default_factory=list)
    epoch_times: list[float] = field(default_factory=list)


class Trainer:
    """Robust training supervisor for Classical and Hybrid Quantum-Classical models."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler=None,
        device: str = "cpu",
        checkpoint_dir: Path | None = None,
        early_stopping_patience: int = 5,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.early_stopping_patience = early_stopping_patience

        self.criterion = criterion or nn.CrossEntropyLoss()
        self.optimizer = optimizer or torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        self.scheduler = scheduler or torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="max", factor=0.5, patience=2
        )

        self.checkpoint_dir = checkpoint_dir or Path("./checkpoints")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_checkpoint_path = self.checkpoint_dir / "best_model.pt"

        self.history = TrainingHistory()
        self.best_val_acc = 0.0
        self.patience_counter = 0

    def train_epoch(self) -> tuple[float, float]:
        """Runs a single training epoch across the training dataset."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in self.train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()

            # Gradient clipping for quantum-classical numerical stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / max(1, total)
        epoch_acc = 100.0 * correct / max(1, total)
        return epoch_loss, epoch_acc

    def validate_epoch(self) -> tuple[float, float]:
        """Runs evaluation across the validation dataset."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(images)
                loss = self.criterion(logits, labels)

                total_loss += loss.item() * images.size(0)
                preds = torch.argmax(logits, dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_loss = total_loss / max(1, total)
        val_acc = 100.0 * correct / max(1, total)
        return val_loss, val_acc

    def fit(
        self,
        epochs: int = 10,
        epoch_callback: Callable[[int, dict[str, float]], None] | None = None,
    ) -> TrainingHistory:
        """Executes full training loop across requested epochs with early stopping."""
        print(f"[*] Starting training on device: {self.device} for {epochs} epochs...")

        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate_epoch()
            epoch_time = time.time() - t0

            # Step scheduler based on validation accuracy
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]

            # Record metrics
            self.history.train_loss.append(train_loss)
            self.history.val_loss.append(val_loss)
            self.history.train_acc.append(train_acc)
            self.history.val_acc.append(val_acc)
            self.history.learning_rates.append(current_lr)
            self.history.epoch_times.append(epoch_time)

            print(
                f"Epoch {epoch:02d}/{epochs:02d} [{epoch_time:.1f}s] - "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}% (lr={current_lr:.1e})"
            )

            if epoch_callback:
                epoch_callback(epoch, {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_acc": train_acc,
                    "val_acc": val_acc,
                    "epoch_time": epoch_time,
                })

            # Checkpoint best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.patience_counter = 0
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                }, self.best_checkpoint_path)
                print(f"  --> Saved new best checkpoint (Val Acc: {val_acc:.2f}%) to {self.best_checkpoint_path}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.early_stopping_patience:
                    print(f"[*] Early stopping triggered after {epoch} epochs.")
                    break

        # Load best model weights before returning
        if self.best_checkpoint_path.exists():
            checkpoint = torch.load(self.best_checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[*] Restored best model weights with Val Acc: {checkpoint['val_acc']:.2f}%")

        return self.history
