"""Model registry for telemetry forecasting and reconstruction architectures."""

from __future__ import annotations

from typing import Any

from torch import nn

from space_ai.telemetry.models.lstm_ae import LSTMAE
from space_ai.telemetry.models.lstm_forecaster import LSTMForecaster
from space_ai.telemetry.models.tcn_ae import TCNAE


def build_telemetry_model(
    model_cfg: dict[str, Any], n_channels: int, window_size: int
) -> nn.Module:
    """Instantiate a telemetry anomaly detection model from config."""
    name = str(model_cfg.get("name", "lstm_ae")).lower()
    if name == "lstm_forecaster":
        return LSTMForecaster(
            n_channels=n_channels,
            hidden_size=int(model_cfg.get("hidden_size", 80)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.3)),
        )
    if name == "lstm_ae":
        return LSTMAE(
            n_channels=n_channels,
            hidden_size=int(model_cfg.get("hidden_size", 64)),
            latent_dim=int(model_cfg.get("latent_dim", 32)),
            num_layers=int(model_cfg.get("num_layers", 2)),
            dropout=float(model_cfg.get("dropout", 0.2)),
            window_size=window_size,
        )
    if name == "tcn_ae":
        dilations = tuple(int(d) for d in model_cfg.get("dilations", [1, 2, 4, 8]))
        return TCNAE(
            n_channels=n_channels,
            hidden_channels=int(model_cfg.get("hidden_channels", 48)),
            latent_dim=int(model_cfg.get("latent_dim", 24)),
            kernel_size=int(model_cfg.get("kernel_size", 3)),
            dilations=dilations,
            dropout=float(model_cfg.get("dropout", 0.15)),
        )
    raise ValueError(f"Unknown telemetry model name: '{name}'")
