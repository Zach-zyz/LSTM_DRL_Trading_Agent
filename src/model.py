"""Phase 3: LSTM 3-class direction classifier. See LSTM_GOLD_FOREX_MODEL_PLAN.md section 10."""

from __future__ import annotations

import torch
from torch import nn


class LSTMClassifier(nn.Module):
    def __init__(self, n_features: int, hidden_size: int, num_layers: int, dropout: float, n_classes: int = 3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, lookback_bars, n_features]
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # [batch, hidden_size] -- final layer's final hidden state
        logits = self.fc(self.dropout(last_hidden))  # raw logits, no softmax (CrossEntropyLoss applies it)
        return logits


def get_device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
