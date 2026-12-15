"""Unit tests verifying DetectorWrapper streaming scores equal batch scores."""

from __future__ import annotations

import numpy as np
import pytest

from space_ai.data.windowing import ChannelScaler
from space_ai.fault_aware.detector_wrapper import DetectorWrapper
from space_ai.telemetry.models import build_telemetry_model


@pytest.mark.parametrize("model_name", ["lstm_forecaster", "lstm_ae", "tcn_ae"])
def test_streaming_detector_matches_batch_scores(model_name: str) -> None:
    rng = np.random.default_rng(42)
    n_channels = 7
    window_size = 12
    horizon = 1 if model_name == "lstm_forecaster" else 0

    train_seq = rng.normal(0.0, 1.0, size=(80, n_channels)).astype(np.float32)
    test_seq = rng.normal(0.0, 1.0, size=(50, n_channels)).astype(np.float32)
    test_seq[30:40, 2] += 6.0  # inject anomaly

    scaler = ChannelScaler().fit(train_seq)
    model_cfg = {
        "name": model_name,
        "hidden_size": 16,
        "latent_dim": 8,
        "num_layers": 1,
        "hidden_channels": 16,
        "kernel_size": 3,
        "dilations": [1, 2],
        "dropout": 0.0,
    }
    model = build_telemetry_model(model_cfg, n_channels=n_channels, window_size=window_size)
    model.eval()

    wrapper = DetectorWrapper(
        model=model,
        scaler=scaler,
        window_size=window_size,
        threshold=1.5,
        channel_scales=np.ones(n_channels, dtype=np.float64),
        channel_thresholds=np.full(n_channels, 1.0, dtype=np.float64),
        smoothing_window=4,
        horizon=horizon,
    )

    batch_scores, batch_flags, batch_ch_flags = wrapper.score_sequence(test_seq)

    wrapper.reset()
    stream_scores = []
    stream_flags = []
    stream_ch_flags = []
    for step in range(len(test_seq)):
        sc, fl, ch_fl = wrapper.step(test_seq[step])
        stream_scores.append(sc)
        stream_flags.append(fl)
        stream_ch_flags.append(ch_fl)

    np.testing.assert_allclose(np.array(stream_scores), batch_scores, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(np.array(stream_flags), batch_flags)
    np.testing.assert_array_equal(np.stack(stream_ch_flags, axis=0), batch_ch_flags)
