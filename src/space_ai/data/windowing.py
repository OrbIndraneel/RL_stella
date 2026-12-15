"""Sliding window construction and train-only scaling without train/test leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ChannelScaler:
    """Standard scaler fit strictly on training telemetry."""

    mean: np.ndarray | None = None
    std: np.ndarray | None = None

    def fit(self, train_data: np.ndarray) -> ChannelScaler:
        """Fit per-feature mean and std on `train_data` only."""
        arr = np.asarray(train_data, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (T, C), got shape {arr.shape}")
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Standardize `data` using train statistics."""
        if self.mean is None or self.std is None:
            raise RuntimeError("ChannelScaler must be fitted before transform().")
        arr = np.asarray(data, dtype=np.float32)
        return ((arr - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, train_data: np.ndarray) -> np.ndarray:
        """Fit on `train_data` and return standardized array."""
        return self.fit(train_data).transform(train_data)

    def state_dict(self) -> dict[str, Any]:
        """Return serializable scaler parameters."""
        if self.mean is None or self.std is None:
            raise RuntimeError("Scaler not fitted.")
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> ChannelScaler:
        """Reconstruct a fitted scaler from saved parameters."""
        return cls(
            mean=np.asarray(state["mean"], dtype=np.float32),
            std=np.asarray(state["std"], dtype=np.float32),
        )


def split_train_val(
    train_data: np.ndarray,
    val_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split training series into train and validation slices."""
    arr = np.asarray(train_data, dtype=np.float32)
    if not (0.0 < val_fraction < 0.5):
        raise ValueError(f"val_fraction must be in (0, 0.5), got {val_fraction}")
    split_idx = int(len(arr) * (1.0 - val_fraction))
    if split_idx <= 0 or split_idx >= len(arr):
        raise ValueError(f"Series of length {len(arr)} is too short for val_fraction={val_fraction}")
    return arr[:split_idx], arr[split_idx:]


def create_windows(
    data: np.ndarray,
    window_size: int,
    horizon: int = 1,
    step_size: int = 1,
    labels: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Create sliding windows for forecasting (`horizon > 0`) or reconstruction (`horizon == 0`).

    Returns `(X, Y, target_indices, target_labels)`:
    - `X`: `(N, window_size, C)`
    - `Y`: `(N, C)` when `horizon > 0`, or `(N, window_size, C)` when `horizon == 0`
    - `target_indices`: index into `data` corresponding to each window's prediction/score step
    - `target_labels`: optional `(N,)` binary labels aligned with `target_indices`
    """
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D data (T, C), got shape {arr.shape}")
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if horizon < 0:
        raise ValueError(f"horizon must be >= 0, got {horizon}")
    if step_size < 1:
        raise ValueError(f"step_size must be >= 1, got {step_size}")

    n_steps = arr.shape[0]
    if horizon > 0:
        max_start = n_steps - window_size - horizon + 1
    else:
        max_start = n_steps - window_size + 1

    if max_start <= 0:
        raise ValueError(
            f"Series length {n_steps} is too short for window_size={window_size}, horizon={horizon}."
        )

    starts = np.arange(0, max_start, step_size, dtype=np.int64)
    x_list = [arr[s : s + window_size] for s in starts]
    X = np.stack(x_list, axis=0).astype(np.float32)

    if horizon > 0:
        target_indices = starts + window_size + horizon - 1
        Y = arr[target_indices].astype(np.float32)
    else:
        target_indices = starts + window_size - 1
        Y = X.copy()

    target_labels: np.ndarray | None = None
    if labels is not None:
        lbl = np.asarray(labels, dtype=np.int64).ravel()
        if lbl.shape[0] != n_steps:
            raise ValueError(f"labels length {lbl.shape[0]} != data length {n_steps}")
        target_labels = lbl[target_indices]

    return X, Y, target_indices, target_labels


def align_window_scores(
    window_scores: np.ndarray,
    target_indices: np.ndarray,
    series_length: int,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Map per-window scores onto a full `(series_length,)` timeline."""
    out = np.full(series_length, fill_value, dtype=np.float64)
    scores = np.asarray(window_scores, dtype=np.float64).ravel()
    idx = np.asarray(target_indices, dtype=np.int64).ravel()
    if scores.shape != idx.shape:
        raise ValueError(f"Score shape {scores.shape} != target_indices shape {idx.shape}")
    out[idx] = scores
    return out
