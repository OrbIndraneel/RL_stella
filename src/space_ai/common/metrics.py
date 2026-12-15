"""Evaluation metrics: point-adjusted & strict F1, event-wise PR, latency, bootstrap CIs."""

from __future__ import annotations

import numpy as np


def _to_binary_array(arr: np.ndarray | list[int]) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int64).ravel()
    return (a > 0).astype(np.int64)


def extract_events(labels: np.ndarray | list[int]) -> list[tuple[int, int]]:
    """Return contiguous positive intervals as `(start, end_exclusive)` tuples."""
    y = _to_binary_array(labels)
    if y.size == 0:
        return []
    events: list[tuple[int, int]] = []
    in_event = False
    start = 0
    for idx, val in enumerate(y):
        if val == 1 and not in_event:
            in_event = True
            start = idx
        elif val == 0 and in_event:
            events.append((start, idx))
            in_event = False
    if in_event:
        events.append((start, int(y.size)))
    return events


def point_adjust_predictions(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> np.ndarray:
    """Apply standard Telemanom/OmniAnomaly point-adjustment to `y_pred`.

    If at least one point inside a contiguous ground-truth anomaly segment is
    predicted positive, the entire segment is marked positive.
    """
    yt = _to_binary_array(y_true)
    yp = _to_binary_array(y_pred).copy()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    for start, end in extract_events(yt):
        if np.any(yp[start:end] == 1):
            yp[start:end] = 1
    return yp


def binary_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, float]:
    """Compute precision, recall, F1, false-alarm rate, and confusion counts."""
    yt = _to_binary_array(y_true)
    yp = _to_binary_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "far": float(far),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def event_wise_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, float]:
    """Compute event-wise precision, recall, F1, and detection latency."""
    yt = _to_binary_array(y_true)
    yp = _to_binary_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    true_events = extract_events(yt)
    pred_events = extract_events(yp)

    latencies: list[int] = []
    detected_true = 0
    for ts, te in true_events:
        hits = np.flatnonzero(yp[ts:te] == 1)
        if hits.size > 0:
            detected_true += 1
            latencies.append(int(hits[0]))

    matched_pred = 0
    for ps, pe in pred_events:
        if np.any(yt[ps:pe] == 1):
            matched_pred += 1

    n_true = len(true_events)
    n_pred = len(pred_events)

    if n_true == 0 and n_pred == 0:
        precision, recall, f1 = 1.0, 1.0, 1.0
    else:
        precision = matched_pred / n_pred if n_pred > 0 else 0.0
        recall = detected_true / n_true if n_true > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_latency": float(np.mean(latencies)) if latencies else float("nan"),
        "median_latency": float(np.median(latencies)) if latencies else float("nan"),
        "n_true_events": n_true,
        "n_pred_events": n_pred,
        "n_detected_events": detected_true,
    }


def compute_anomaly_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
) -> dict[str, dict[str, float]]:
    """Return strict, point-adjusted, and event-wise anomaly metrics."""
    strict = binary_classification_metrics(y_true, y_pred)
    pa_pred = point_adjust_predictions(y_true, y_pred)
    point_adjusted = binary_classification_metrics(y_true, pa_pred)
    event_wise = event_wise_metrics(y_true, y_pred)
    return {
        "strict": strict,
        "point_adjusted": point_adjusted,
        "event_wise": event_wise,
    }


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Compute sample mean and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    if arr.size == 1 or n_resamples <= 0:
        val = float(arr[0])
        return {"mean": val, "ci_low": val, "ci_high": val}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {"mean": float(arr.mean()), "ci_low": low, "ci_high": high}


def paired_bootstrap_test(
    a_values: np.ndarray | list[float],
    b_values: np.ndarray | list[float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float]:
    """Paired bootstrap comparison of `a - b` (mean diff, CI, two-sided p-value)."""
    a = np.asarray(a_values, dtype=np.float64)
    b = np.asarray(b_values, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match in shape: {a.shape} vs {b.shape}")
    diff = a - b
    diff = diff[~np.isnan(diff)]
    if diff.size == 0:
        return {
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    boot_diffs = diff[idx].mean(axis=1)
    low = float(np.quantile(boot_diffs, alpha / 2.0))
    high = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    p_le_zero = float(np.mean(boot_diffs <= 0.0))
    p_ge_zero = float(np.mean(boot_diffs >= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_le_zero, p_ge_zero)))
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": low,
        "ci_high": high,
        "p_value": p_val,
    }
