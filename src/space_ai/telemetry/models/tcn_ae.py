"""Dilated causal Temporal Convolutional Network (TCN) autoencoder."""

from __future__ import annotations

import torch
from torch import nn


class _CausalConvBlock(nn.Module):
    """Residual dilated causal 1D convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def _causal_conv(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        if self.pad > 0:
            x = nn.functional.pad(x, (self.pad, 0))
        return conv(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self._causal_conv(x, self.conv1)))
        h = self.drop(self.act(self._causal_conv(h, self.conv2)))
        return h + self.skip(x)


class TCNAE(nn.Module):
    """Dilated causal TCN autoencoder for multivariate telemetry."""

    is_forecaster: bool = False

    def __init__(
        self,
        n_channels: int,
        hidden_channels: int = 48,
        latent_dim: int = 24,
        kernel_size: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels

        enc_layers: list[nn.Module] = []
        in_ch = n_channels
        for d in dilations:
            enc_layers.append(_CausalConvBlock(in_ch, hidden_channels, kernel_size, d, dropout))
            in_ch = hidden_channels
        self.encoder = nn.Sequential(*enc_layers)
        self.to_latent = nn.Conv1d(hidden_channels, latent_dim, kernel_size=1)
        self.from_latent = nn.Conv1d(latent_dim, hidden_channels, kernel_size=1)

        dec_layers: list[nn.Module] = []
        for d in reversed(dilations):
            dec_layers.append(
                _CausalConvBlock(hidden_channels, hidden_channels, kernel_size, d, dropout)
            )
        self.decoder = nn.Sequential(*dec_layers)
        self.head = nn.Conv1d(hidden_channels, n_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct input `(B, W, C)` using strictly causal dilated convolutions."""
        xt = x.transpose(1, 2)  # (B, C, W)
        h = self.encoder(xt)
        z = torch.tanh(self.to_latent(h))
        dec = self.decoder(self.from_latent(z))
        out = self.head(dec)
        return out.transpose(1, 2)

    def compute_errors(self, x: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """Return causal last-step per-channel reconstruction error `(B, C)`."""
        recon = self.forward(x)
        return torch.abs(x[:, -1, :] - recon[:, -1, :])
