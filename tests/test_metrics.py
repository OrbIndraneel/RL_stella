"""Unit tests for anomaly detection and bootstrap metrics."""

from __future__ import annotations

import numpy as np
import pytest

from space_ai.common.metrics import (
    bootstrap_ci,
    compute_anomaly_metrics,
    event_wise_metrics,
    paired_bootstrap_test,
    point_adjust_predictions,
)


def test_point_adjust_inflates_segment_when_one_point_hit() -> None:
    y_true = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0])
    y_pred = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0])

    pa = point_adjust_predictions(y_true, y_pred)
    expected = np.array([0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(pa, expected)


def test_point_adjust_no_anomalies_and_false_positives() -> None:
    y_true = np.array([0, 0, 0, 0, 0])
    y_pred = np.array([0, 1, 0, 0, 0])

    pa = point_adjust_predictions(y_true, y_pred)
    np.testing.assert_array_equal(pa, y_pred)

    metrics = compute_anomaly_metrics(y_true, y_pred)
    assert metrics["strict"]["precision"] == 0.0
    assert metrics["strict"]["recall"] == 1.0
    assert metrics["strict"]["far"] == pytest.approx(0.2)
    assert metrics["event_wise"]["precision"] == 0.0
    assert metrics["event_wise"]["n_true_events"] == 0
    assert metrics["event_wise"]["n_pred_events"] == 1


def test_strict_vs_point_adjusted_and_event_latency() -> None:
    y_true = np.array([0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0])
    y_pred = np.array([0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0])

    m = compute_anomaly_metrics(y_true, y_pred)
    # Strict: TP=2 (indices 3,8), FP=1 (index 6), FN=5 -> lower recall/F1 than PA
    assert m["strict"]["f1"] < m["point_adjusted"]["f1"]
    assert m["point_adjusted"]["recall"] == 1.0

    # Event-wise: 2 true events [1..4] and [7..9].
    # First event detected at idx 3 -> latency = 2.
    # Pred event [6..6] is FP; [8..8] overlaps [7..9] -> latency = 1.
    ew = event_wise_metrics(y_true, y_pred)
    assert ew["n_true_events"] == 2
    assert ew["n_detected_events"] == 2
    assert ew["recall"] == 1.0
    assert ew["precision"] == pytest.approx(2.0 / 3.0)
    assert ew["mean_latency"] == pytest.approx(1.5)


def test_bootstrap_ci_and_paired_test() -> None:
    a = np.array([0.8, 0.85, 0.9, 0.82, 0.88])
    b = np.array([0.4, 0.45, 0.5, 0.42, 0.48])
    ci = bootstrap_ci(a, n_resamples=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    paired = paired_bootstrap_test(a, b, n_resamples=500, seed=42)
    assert paired["mean_diff"] == pytest.approx(0.4)
    assert paired["ci_low"] > 0.0
    assert paired["p_value"] < 0.05
