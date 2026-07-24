"""Phase 3: LSTM training loop -- seed fixing, DataLoaders, loss selection,
per-epoch train/eval, Early Stopping, checkpointing, gated final test eval."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import ClassificationReport, evaluate_predictions, report_to_dict
from src.model import LSTMClassifier, get_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def make_dataloader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y.astype(np.int64), dtype=torch.long)
    dataset = TensorDataset(X_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def compute_class_weights(y_train: np.ndarray, mode: str, n_classes: int = 3) -> torch.Tensor:
    """Uses TRAIN-set label frequencies only -- computing weights from val/test
    frequencies would leak distributional information about the eval set into
    the loss function."""
    counts = np.bincount(y_train.astype(np.int64), minlength=n_classes).astype(np.float64)
    counts = np.clip(counts, a_min=1.0, a_max=None)
    inverse_freq = counts.sum() / (n_classes * counts)
    weights = np.sqrt(inverse_freq) if mode == "sqrt_balanced" else inverse_freq
    return torch.tensor(weights, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Minimal multi-class focal loss: FL = -alpha_t * (1 - p_t)^gamma * log(p_t)."""

    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_term = (1.0 - target_probs) ** self.gamma
        loss = -focal_term * target_log_probs
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * loss
        return loss.mean()


def build_loss_fn(cfg, y_train: np.ndarray, device: torch.device) -> nn.Module:
    if cfg.lstm.loss == "cross_entropy":
        return nn.CrossEntropyLoss(label_smoothing=cfg.lstm.label_smoothing)
    class_weights = compute_class_weights(y_train, cfg.lstm.class_weight_mode).to(device)
    if cfg.lstm.loss == "class_weighted":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.lstm.label_smoothing)
    if cfg.lstm.loss == "focal":
        return FocalLoss(gamma=cfg.lstm.focal_gamma, alpha=class_weights)
    raise ValueError(f"unknown loss type {cfg.lstm.loss}")  # unreachable given config validation


def train_one_epoch(model, loader, loss_fn, optimizer, device) -> float:
    model.train()
    total_loss, n_samples = 0.0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        n_samples += len(y_batch)
    return total_loss / n_samples


@torch.no_grad()
def evaluate_epoch(model, loader, loss_fn, device, label_map: dict) -> tuple[float, ClassificationReport, np.ndarray]:
    """Returns (avg_loss, ClassificationReport, predicted_probabilities [n, 3])."""
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_preds, all_targets, all_probs = [], [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = loss_fn(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        n_samples += len(y_batch)

        probs = torch.softmax(logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_preds.append(probs.argmax(dim=-1).cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_targets)
    probs_arr = np.concatenate(all_probs)
    report = evaluate_predictions(y_true, y_pred, label_map)
    return total_loss / n_samples, report, probs_arr


@dataclass
class EarlyStopper:
    patience: int
    best_score: float = -float("inf")
    n_bad_epochs: int = 0
    should_stop: bool = False

    def step(self, val_score: float) -> bool:
        """Returns True if val_score is a new best."""
        if val_score > self.best_score:
            self.best_score = val_score
            self.n_bad_epochs = 0
            return True
        self.n_bad_epochs += 1
        if self.n_bad_epochs >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(model, optimizer, epoch: int, val_score: float, cfg, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "val_score": val_score,
        "config_snapshot": cfg.raw,
    }, path)


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    val_loss: float
    val_report: dict
    val_pred_prob_summary: dict


def append_history(history: list[EpochRecord], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump([asdict(r) for r in history], f, indent=2)


def run_training(dataset_seq: dict, cfg) -> dict:
    """Top-level orchestration: seed, build loaders/model/loss/optimizer, run
    epochs with early stopping, save best checkpoint + history. Does NOT touch
    the test set -- that only happens via the separately-gated
    run_final_test_evaluation, called explicitly from the CLI script."""
    set_seed(cfg.lstm.random_seed)
    device = get_device()

    train_loader = make_dataloader(dataset_seq["X_train"], dataset_seq["y_train"], cfg.lstm.batch_size, shuffle=True)
    val_loader = make_dataloader(dataset_seq["X_val"], dataset_seq["y_val"], cfg.lstm.batch_size, shuffle=False)

    n_features = len(dataset_seq["feature_columns"])
    model = LSTMClassifier(n_features, cfg.lstm.hidden_size, cfg.lstm.num_layers, cfg.lstm.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lstm.learning_rate, weight_decay=cfg.lstm.weight_decay)
    loss_fn = build_loss_fn(cfg, dataset_seq["y_train"], device)

    stopper = EarlyStopper(patience=cfg.lstm.early_stopping_patience)
    history: list[EpochRecord] = []
    checkpoint_path = os.path.join(cfg.paths["models_dir"], "lstm_checkpoint.pt")
    history_path = os.path.join(cfg.paths["reports_dir"], cfg.lstm.history_filename)

    best_val_report = None

    for epoch in range(1, cfg.lstm.max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss, val_report, val_probs = evaluate_epoch(model, val_loader, loss_fn, device, cfg.labeling.label_map)
        val_score = val_report.macro_f1 if cfg.lstm.early_stopping_metric == "macro_f1" else val_report.balanced_accuracy

        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_macro_f1={val_report.macro_f1:.4f}  val_balanced_acc={val_report.balanced_accuracy:.4f}  "
              f"val_acc={val_report.accuracy:.4f}")

        is_best = stopper.step(val_score)
        if is_best:
            save_checkpoint(model, optimizer, epoch, val_score, cfg, checkpoint_path)
            best_val_report = val_report

        history.append(EpochRecord(
            epoch=epoch, train_loss=train_loss, val_loss=val_loss,
            val_report=report_to_dict(val_report),
            val_pred_prob_summary={
                name: {"mean": float(val_probs[:, idx].mean()), "std": float(val_probs[:, idx].std())}
                for name, idx in cfg.labeling.label_map.items()
            },
        ))
        append_history(history, history_path)

        if stopper.should_stop:
            print(f"Early stopping at epoch {epoch} (no improvement in {cfg.lstm.early_stopping_patience} epochs)")
            break

    return {
        "model": model, "device": device, "loss_fn": loss_fn, "history": history,
        "best_val_score": stopper.best_score, "best_val_report": best_val_report,
        "checkpoint_path": checkpoint_path,
    }


def run_final_test_evaluation(model, X_test, y_test, loss_fn, device, label_map, batch_size) -> ClassificationReport:
    """Must be called explicitly and only once, from scripts/run_train_lstm.py
    behind --final-test. Never invoked from run_training."""
    test_loader = make_dataloader(X_test, y_test, batch_size, shuffle=False)
    _, report, _ = evaluate_epoch(model, test_loader, loss_fn, device, label_map)
    return report
