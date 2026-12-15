"""Unit tests for windowing and train-only scaling (no train/test leakage)."""

from __future__ import annotations

import numpy as np
import pytest

from space_ai.data.windowing import (
    ChannelScaler,
    align_window_scores,
    create_windows,
    split_train_val,
)


def test_scaler_fits_only_on_train_no_leakage() -> None:
    rng = np.random.default_rng(7)
    train = rng.normal(loc=0.0, scale=1.0, size=(200, 4)).astype(np.float32)
    # Test set has huge shift/scale; scaler must NOT change when test changes
    test_a = np.ones((50, 4), dtype=np.float32) * 100.0
    test_b = np.ones((50, 4), dtype=np.float32) * 10000.0

    scaler = ChannelScaler().fit(train)
    train_scaled = scaler.transform(train)
    assert np.allclose(train_scaled.mean(axis=0), 0.0, atol=1e-5)

    out_a = scaler.transform(test_a)
    out_b = scaler.transform(test_b)
    assert np.all(out_b > out_a)
    # Verify roundtrip state_dict
    restored = ChannelScaler.from_state_dict(scaler.state_dict())
    np.testing.assert_allclose(restored.transform(test_a), out_a)


def test_chronological_train_val_split_preserves_order() -> None:
    series = np.arange(100, dtype=np.float32)[:, None]
    tr, va = split_train_val(series, val_fraction=0.2)
    assert len(tr) == 80
    assert len(va) == 20
    assert tr[-1, 0] < va[0, 0]


def test_create_windows_forecasting_and_reconstruction() -> None:
    data = np.arange(20, dtype=np.float32)[:, None] * np.array([[1.0, 2.0]], dtype=np.float32)
    labels = np.zeros(20, dtype=np.int64)
    labels[10:15] = 1

    # Forecasting: window=5, horizon=1 -> target at t+5
    X_f, Y_f, idx_f, lbl_f = create_windows(data, window_size=5, horizon=1, labels=labels)
    assert X_f.shape == (15, 5, 2)
    assert Y_f.shape == (15, 2)
    assert idx_f[0] == 5
    assert idx_f[-1] == 19
    np.testing.assert_allclose(Y_f[0], data[5])
    assert lbl_f is not None
    assert lbl_f[5] == 1  # index 10

    # Reconstruction: window=5, horizon=0 -> causal target index at t+4
    X_r, Y_r, idx_r, lbl_r = create_windows(data, window_size=5, horizon=0, labels=labels)
    assert X_r.shape == (16, 5, 2)
    assert Y_r.shape == (16, 5, 2)
    np.testing.assert_allclose(X_r, Y_r)
    assert idx_r[0] == 4
    assert idx_r[-1] == 19
    assert lbl_r is not None
    assert lbl_r[6] == 1  # index 10

    aligned = align_window_scores(np.arange(len(idx_r), dtype=np.float64), idx_r, series_length=20)
    assert aligned.shape == (20,)
    assert aligned[4] == pytest.approx(0.0)
    assert aligned[19] == pytest.approx(15.0)
