"""Nonparametric dynamic thresholding (Telemanom-style) and percentile baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from space_ai.common.metrics import extract_events


@dataclass
class EWMAFilter:
    """Streaming and batch-equivalent EWMA smoother."""

    window: int = 30
    value: float | None = None

    @property
    def alpha(self) -> float:
        return 2.0 / (max(1, self.window) + 1.0)

    def reset(self) -> None:
        self.value = None

    def step(self, x: float) -> float:
        """Update filter with one scalar observation and return smoothed value."""
        if self.value is None:
            self.value = float(x)
        else:
            a = self.alpha
            self.value = a * float(x) + (1.0 - a) * self.value
        return self.value

    def smooth_series(self, series: np.ndarray) -> np.ndarray:
        """Apply exact step-by-step EWMA across a 1D array."""
        arr = np.asarray(series, dtype=np.float64).ravel()
        out = np.empty_like(arr)
        self.reset()
        for i, val in enumerate(arr):
            out[i] = self.step(float(val))
        return out


def ewma_smooth(series: np.ndarray, window: int = 30) -> np.ndarray:
    """Smooth a 1D error series using EWMA."""
    return EWMAFilter(window=window).smooth_series(series)


def _find_best_window_threshold(
    e_s: np.ndarray,
    z_values: np.ndarray,
    min_percent: float = 0.1,
) -> float:
    """Select nonparametric dynamic threshold epsilon = mean(e_s) + z * std(e_s)."""
    if e_s.size == 0:
        return 0.0
    mean_e = float(np.mean(e_s))
    std_e = float(np.std(e_s))
    if std_e < 1e-12:
        return mean_e + 1e-6

    best_score = -1.0
    best_eps = mean_e + float(z_values[0]) * std_e

    for z in z_values:
        eps = mean_e + float(z) * std_e
        pruned_idx = e_s < eps
        if not np.any(pruned_idx) or np.all(pruned_idx):
            continue

        above = e_s[~pruned_idx]
        # Avoid trivial thresholds that flag too much of the window
        if above.size > max(1, int(0.45 * e_s.size)):
            continue

        below = e_s[pruned_idx]
        delta_mean = mean_e - float(np.mean(below))
        delta_std = std_e - float(np.std(below))

        anom_events = extract_events((e_s >= eps).astype(np.int64))
        n_seq = len(anom_events)
        denom = float(n_seq**2 + above.size)
        if denom <= 0:
            continue

        score = ((delta_mean / (mean_e + 1e-9)) + (delta_std / (std_e + 1e-9))) / denom
        if score > best_score:
            best_score = score
            best_eps = eps

    return float(best_eps)


def _prune_false_positives(
    e_s: np.ndarray,
    preds: np.ndarray,
    p_min: float = 0.13,
) -> np.ndarray:
    """Telemanom false-positive pruning based on relative peak drops."""
    events = extract_events(preds)
    if not events:
        return preds

    peaks = [(s, e, float(np.max(e_s[s:e]))) for s, e in events]
    non_anom_vals = e_s[preds == 0]
    baseline_max = float(np.max(non_anom_vals)) if non_anom_vals.size > 0 else 0.0

    # Sort descending by peak error
    ordered = sorted(peaks, key=lambda item: item[2], reverse=True)
    pruned = preds.copy()

    for idx, (_s, _e, peak_val) in enumerate(ordered):
        if idx + 1 < len(ordered):
            next_peak = ordered[idx + 1][2]
        else:
            next_peak = baseline_max
        ref = max(next_peak, baseline_max)
        rel_diff = (peak_val - ref) / (peak_val + 1e-12)
        if rel_diff < p_min:
            # Once a lower-ranked sequence fails the drop test, prune it and remaining weaker peaks
            for ps, pe, _ in ordered[idx:]:
                pruned[ps:pe] = 0
            break
    return pruned


def dynamic_threshold_telemanom(
    smoothed_errors: np.ndarray,
    window_size: int = 2100,
    z_range: tuple[float, float, float] = (2.5, 10.0, 0.5),
    p_min: float = 0.13,
    min_percent: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Run Telemanom nonparametric dynamic thresholding with pruning.

    Returns `(binary_predictions, per_step_thresholds)`.
    """
    e_s = np.asarray(smoothed_errors, dtype=np.float64).ravel()
    n = e_s.size
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    z_start, z_stop, z_step = z_range
    z_values = np.arange(z_start, z_stop + 1e-9, z_step, dtype=np.float64)
    if z_values.size == 0:
        z_values = np.array([3.0], dtype=np.float64)

    preds = np.zeros(n, dtype=np.int64)
    thresholds = np.zeros(n, dtype=np.float64)

    win = max(50, int(window_size))
    if n <= win:
        eps = _find_best_window_threshold(e_s, z_values, min_percent=min_percent)
        thresholds[:] = eps
        preds[:] = (e_s >= eps).astype(np.int64)
    else:
        step = max(1, win // 2)
        for start in range(0, n, step):
            end = min(n, start + win)
            seg = e_s[start:end]
            if seg.size < 20 and start > 0:
                eps = thresholds[start - 1]
            else:
                eps = _find_best_window_threshold(seg, z_values, min_percent=min_percent)
            thresholds[start:end] = eps
            preds[start:end] = np.maximum(preds[start:end], (seg >= eps).astype(np.int64))
            if end == n:
                break

    preds = _prune_false_positives(e_s, preds, p_min=p_min)
    return preds, thresholds


def percentile_threshold(
    smoothed_errors: np.ndarray,
    percentile: float = 99.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed percentile thresholding baseline."""
    e_s = np.asarray(smoothed_errors, dtype=np.float64).ravel()
    if e_s.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    eps = float(np.percentile(e_s, percentile))
    preds = (e_s >= eps).astype(np.int64)
    thresholds = np.full_like(e_s, eps, dtype=np.float64)
    return preds, thresholds


def apply_threshold(
    raw_errors: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth raw anomaly errors and apply configured thresholding.

    Returns `(preds, smoothed_errors, thresholds)`.
    """
    smooth_win = int(cfg.get("smoothing_window", 30))
    smoothed = ewma_smooth(raw_errors, window=smooth_win)
    method = str(cfg.get("method", "dynamic")).lower()
    if method == "dynamic":
        z_raw = cfg.get("z_range", [2.5, 10.0, 0.5])
        z_tuple = (float(z_raw[0]), float(z_raw[1]), float(z_raw[2]))
        preds, thresholds = dynamic_threshold_telemanom(
            smoothed,
            window_size=int(cfg.get("window_size", 2100)),
            z_range=z_tuple,
            p_min=float(cfg.get("p_min", 0.13)),
            min_percent=float(cfg.get("min_percent", 0.1)),
        )
    elif method == "percentile":
        preds, thresholds = percentile_threshold(
            smoothed,
            percentile=float(cfg.get("percentile", 99.0)),
        )
    else:
        raise ValueError(f"Unknown thresholding method: '{method}'")
    return preds, smoothed, thresholds
