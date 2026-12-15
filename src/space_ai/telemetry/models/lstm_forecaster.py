"""Telemanom-style 2-layer LSTM next-step forecaster."""

from __future__ import annotations

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Multi-channel LSTM forecaster predicting the next telemetry step."""

    is_forecaster: bool = True

    def __init__(
        self,
        n_channels: int,
        hidden_size: int = 80,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        eff_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict next step `(B, C)` from window `x` of shape `(B, W, C)`."""
        out, _ = self.lstm(x)
        last_hidden = self.dropout(out[:, -1, :])
        return self.head(last_hidden)

    def compute_errors(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return per-channel absolute prediction error `(B, C)`."""
        pred = self.forward(x)
        return torch.abs(y - pred)
