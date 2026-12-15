"""Streaming detector wrapper around Project A telemetry models."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from space_ai.common.io import save_checkpoint
from space_ai.common.seed import set_seed
from space_ai.data.windowing import ChannelScaler, create_windows
from space_ai.rl.envs.sensors import N_SENSOR_CHANNELS
from space_ai.telemetry.models import build_telemetry_model
from space_ai.telemetry.thresholding import EWMAFilter


class DetectorWrapper:
    """Streaming anomaly detector maintaining a sliding window buffer.

    Guarantees identical scores and flags between step-by-step `step(obs)`
    and offline `score_sequence(obs_seq)`.
    """

    def __init__(
        self,
        model: nn.Module,
        scaler: ChannelScaler,
        window_size: int,
        threshold: float,
        channel_scales: np.ndarray,
        channel_thresholds: np.ndarray,
        smoothing_window: int = 3,
        horizon: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.model.eval()
        self.scaler = scaler
        self.window_size = int(window_size)
        self.threshold = float(threshold)
        self.channel_scales = np.asarray(channel_scales, dtype=np.float64)
        self.channel_thresholds = np.asarray(channel_thresholds, dtype=np.float64)
        self.smoothing_window = int(smoothing_window)
        self.horizon = int(horizon)
        self.device = torch.device(device)

        self._needed = self.window_size + (1 if self.horizon > 0 else 0)
        self._buffer: deque[np.ndarray] = deque(maxlen=self._needed)
        self._ewma = EWMAFilter(window=self.smoothing_window)

    def reset(self) -> None:
        """Reset streaming window buffer and EWMA filter."""
        self._buffer.clear()
        self._ewma.reset()

    def _compute_channel_flags(self, norm_err: np.ndarray, global_flag: bool) -> np.ndarray:
        if not global_flag:
            return np.zeros(norm_err.shape[0], dtype=np.int64)
        ch_flags = (norm_err >= self.channel_thresholds).astype(np.int64)
        if not np.any(ch_flags):
            ch_flags[int(np.argmax(norm_err))] = 1
        return ch_flags

    @torch.no_grad()
    def step(
        self,
        obs: np.ndarray,
        last_action: np.ndarray | None = None,
    ) -> tuple[float, bool, np.ndarray]:
        """Process one sensor vector and return `(score, flag, per_channel_flags)`."""
        scaled = self.scaler.transform(np.asarray(obs, dtype=np.float32)[None, :])[0]
        self._buffer.append(scaled)

        if len(self._buffer) < self._needed:
            score = self._ewma.step(0.0)
            return float(score), False, np.zeros(scaled.shape[0], dtype=np.int64)

        arr = np.stack(list(self._buffer), axis=0)  # (_needed, C)
        if self.horizon > 0:
            x_t = torch.from_numpy(arr[:-1][None, :, :]).to(self.device)
            y_t = torch.from_numpy(arr[-1][None, :]).to(self.device)
            per_ch = self.model.compute_errors(x_t, y_t).cpu().numpy()[0].astype(np.float64)
        else:
            x_t = torch.from_numpy(arr[None, :, :]).to(self.device)
            per_ch = self.model.compute_errors(x_t).cpu().numpy()[0].astype(np.float64)

        norm_err = per_ch / self.channel_scales
        raw_score = float(np.mean(norm_err))
        smoothed = self._ewma.step(raw_score)
        flag = bool(smoothed >= self.threshold)
        ch_flags = self._compute_channel_flags(norm_err, flag)
        return float(smoothed), flag, ch_flags

    @torch.no_grad()
    def score_sequence(
        self,
        obs_seq: np.ndarray,
        batch_size: int = 256,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Batch-score a full sequence `(T, C)` identically to streaming `step()`."""
        seq = np.asarray(obs_seq, dtype=np.float32)
        t_len, n_ch = seq.shape
        scaled = self.scaler.transform(seq)

        raw_scores = np.zeros(t_len, dtype=np.float64)
        norm_errs = np.zeros((t_len, n_ch), dtype=np.float64)

        if t_len >= self._needed:
            X, Y, idx, _ = create_windows(
                scaled,
                window_size=self.window_size,
                horizon=1 if self.horizon > 0 else 0,
                step_size=1,
            )
            per_ch_list: list[np.ndarray] = []
            for start in range(0, len(X), batch_size):
                bx = torch.from_numpy(X[start : start + batch_size]).to(self.device)
                if self.horizon > 0:
                    by = torch.from_numpy(Y[start : start + batch_size]).to(self.device)
                    err = self.model.compute_errors(bx, by)
                else:
                    err = self.model.compute_errors(bx)
                per_ch_list.append(err.cpu().numpy())
            per_ch_all = np.concatenate(per_ch_list, axis=0).astype(np.float64)
            norm_batch = per_ch_all / self.channel_scales[None, :]
            raw_scores[idx] = norm_batch.mean(axis=1)
            norm_errs[idx] = norm_batch

        ewma = EWMAFilter(window=self.smoothing_window)
        smoothed = ewma.smooth_series(raw_scores)
        flags = smoothed >= self.threshold

        ch_flags = np.zeros((t_len, n_ch), dtype=np.int64)
        for t in range(t_len):
            if flags[t]:
                ch_flags[t] = self._compute_channel_flags(norm_errs[t], True)
        return smoothed, flags, ch_flags


def train_simulator_detector(
    clean_train_seqs: list[np.ndarray],
    clean_val_seqs: list[np.ndarray],
    detector_cfg: dict[str, Any],
    checkpoint_path: Path | None = None,
    seed: int = 0,
    logger: Any | None = None,
) -> DetectorWrapper:
    """Train a Project A telemetry detector on clean 2D lander sensor rollouts."""
    set_seed(seed)
    model_name = str(detector_cfg.get("model_name", "lstm_ae")).lower()
    window_size = int(detector_cfg.get("window_size", 32))
    horizon = 1 if model_name == "lstm_forecaster" else 0
    n_channels = int(clean_train_seqs[0].shape[1]) if clean_train_seqs else N_SENSOR_CHANNELS

    scaler = ChannelScaler().fit(np.concatenate(clean_train_seqs, axis=0))

    X_tr_list, Y_tr_list = [], []
    for seq in clean_train_seqs:
        if len(seq) <= window_size + horizon:
            continue
        x_w, y_w, _, _ = create_windows(
            scaler.transform(seq), window_size=window_size, horizon=horizon
        )
        X_tr_list.append(x_w)
        Y_tr_list.append(y_w)

    X_va_list, Y_va_list = [], []
    for seq in clean_val_seqs:
        if len(seq) <= window_size + horizon:
            continue
        x_w, y_w, _, _ = create_windows(
            scaler.transform(seq), window_size=window_size, horizon=horizon
        )
        X_va_list.append(x_w)
        Y_va_list.append(y_w)

    X_tr = np.concatenate(X_tr_list, axis=0)
    Y_tr = np.concatenate(Y_tr_list, axis=0)
    X_va = np.concatenate(X_va_list, axis=0) if X_va_list else X_tr[: min(64, len(X_tr))]
    Y_va = np.concatenate(Y_va_list, axis=0) if Y_va_list else Y_tr[: min(64, len(Y_tr))]

    model_cfg = {
        "name": model_name,
        "hidden_size": int(detector_cfg.get("hidden_size", 32)),
        "latent_dim": int(detector_cfg.get("latent_dim", 16)),
        "num_layers": int(detector_cfg.get("num_layers", 1)),
        "hidden_channels": int(detector_cfg.get("hidden_channels", 32)),
        "kernel_size": int(detector_cfg.get("kernel_size", 3)),
        "dilations": detector_cfg.get("dilations", [1, 2, 4]),
        "dropout": float(detector_cfg.get("dropout", 0.1)),
    }
    model = build_telemetry_model(model_cfg, n_channels=n_channels, window_size=window_size)

    batch_size = int(detector_cfg.get("batch_size", 64))
    epochs = int(detector_cfg.get("epochs", 15))
    lr = float(detector_cfg.get("lr", 1e-3))

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va)),
        batch_size=batch_size,
        shuffle=False,
    )

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best_val = float("inf")
    best_state = deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for bx, by in val_loader:
                va_losses.append(float(loss_fn(model(bx), by).item()))
        va_loss = float(np.mean(va_losses)) if va_losses else 0.0
        if va_loss < best_val:
            best_val = va_loss
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    # Calibrate per-channel scale and global threshold on clean validation rollouts for target FAR
    per_ch_errs: list[np.ndarray] = []
    with torch.no_grad():
        for bx, by in val_loader:
            err = model.compute_errors(bx, by) if horizon > 0 else model.compute_errors(bx)
            per_ch_errs.append(err.cpu().numpy())
    val_err = np.concatenate(per_ch_errs, axis=0).astype(np.float64)
    channel_scales = np.maximum(np.mean(val_err, axis=0) + np.std(val_err, axis=0), 1e-3)

    smoothing_window = int(detector_cfg.get("smoothing_window", 3))
    target_far = float(detector_cfg.get("target_far", 0.02))
    ch_quantile = float(detector_cfg.get("channel_threshold_quantile", 0.98))

    # Build temporary wrapper with unit channel thresholds to calibrate smoothed scores on val seqs
    temp_wrapper = DetectorWrapper(
        model=model,
        scaler=scaler,
        window_size=window_size,
        threshold=1e9,
        channel_scales=channel_scales,
        channel_thresholds=np.ones(n_channels, dtype=np.float64),
        smoothing_window=smoothing_window,
        horizon=horizon,
    )
    clean_scores: list[np.ndarray] = []
    for seq in clean_val_seqs:
        s, _, _ = temp_wrapper.score_sequence(seq)
        if len(s) > window_size:
            clean_scores.append(s[window_size:])
    all_clean_scores = np.concatenate(clean_scores) if clean_scores else np.array([1.0])
    threshold = float(np.quantile(all_clean_scores, max(0.5, 1.0 - target_far)))

    norm_val_err = val_err / channel_scales[None, :]
    channel_thresholds = np.quantile(norm_val_err, ch_quantile, axis=0)

    wrapper = DetectorWrapper(
        model=model,
        scaler=scaler,
        window_size=window_size,
        threshold=threshold,
        channel_scales=channel_scales,
        channel_thresholds=channel_thresholds,
        smoothing_window=smoothing_window,
        horizon=horizon,
    )

    if checkpoint_path is not None:
        save_checkpoint(
            {
                "model_state_dict": model.state_dict(),
                "model_cfg": model_cfg,
                "scaler": scaler.state_dict(),
                "window_size": window_size,
                "horizon": horizon,
                "threshold": threshold,
                "channel_scales": channel_scales,
                "channel_thresholds": channel_thresholds,
                "smoothing_window": smoothing_window,
                "best_val_loss": best_val,
            },
            checkpoint_path,
        )

    if logger:
        logger.info(
            "Trained simulator detector (%s): val_loss=%.5f threshold=%.4f (target_far=%.3f)",
            model_name,
            best_val,
            threshold,
            target_far,
        )
    return wrapper
