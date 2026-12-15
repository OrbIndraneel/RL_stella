"""LSTM encoder-decoder autoencoder for telemetry reconstruction."""

from __future__ import annotations

import torch
from torch import nn


class LSTMAE(nn.Module):
    """Sequence-to-sequence LSTM autoencoder."""

    is_forecaster: bool = False

    def __init__(
        self,
        n_channels: int,
        hidden_size: int = 64,
        latent_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
        window_size: int = 100,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.hidden_size = hidden_size
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.window_size = window_size

        eff_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=n_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.to_latent = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, latent_dim),
            nn.ReLU(),
        )
        self.from_latent = nn.Linear(latent_dim, hidden_size)
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=eff_dropout,
        )
        self.output_proj = nn.Linear(hidden_size, n_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input window `(B, W, C)`."""
        seq_len = x.size(1)
        _, (h_n, _) = self.encoder(x)
        z = self.to_latent(h_n[-1])
        dec_in = self.from_latent(z).unsqueeze(1).expand(-1, seq_len, -1)
        dec_out, _ = self.decoder(dec_in)
        return self.output_proj(dec_out)

    def compute_errors(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """Return causal last-step per-channel reconstruction error `(B, C)`."""
        recon = self.forward(x)
        return torch.abs(x[:, -1, :] - recon[:, -1, :])
