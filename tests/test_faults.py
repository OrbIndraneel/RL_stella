"""Unit tests for fault injection onset, duration, types, and ground-truth labels."""

from __future__ import annotations

import numpy as np
import pytest

from space_ai.rl.envs.lander2d import Lander2DEnv
from space_ai.rl.faults import VALID_FAULT_TYPES, FaultInjectorWrapper


@pytest.mark.parametrize("fault_type", VALID_FAULT_TYPES)
def test_fault_onset_duration_and_labels(fault_type: str) -> None:
    base = Lander2DEnv({"initial_altitude": 50.0, "max_steps": 200, "sensor_noise_std": [0.0] * 7})
    faults_cfg = {
        "channels": [0, 1],
        "n_faulty_channels": [1, 1],
        "onset_range": [10, 10],
        "duration_range": [15, 15],
        "episode_prob": 1.0,
        "severities": {
            "high": {
                "noise_burst_std": 5.0,
                "drift_rate": 0.5,
                "stuck_offset": 2.0,
                "dropout_mode": "zero",
                "scale_factor": 3.0,
            }
        },
    }
    env = FaultInjectorWrapper(
        base,
        faults_cfg=faults_cfg,
        enabled=True,
        forced_fault_type=fault_type,
        forced_severity="high",
    )
    obs, info = env.reset(seed=7)
    assert obs.shape == (7,)
    assert info["fault_active"] is False
    assert int(np.sum(info["fault_mask"])) == 0

    active_steps: list[int] = []
    diffs: list[float] = []
    for step in range(1, 35):
        obs, _, term, trunc, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
        if info["fault_active"]:
            active_steps.append(step)
            diffs.append(float(np.max(np.abs(obs - info["clean_obs"]))))
        else:
            np.testing.assert_allclose(obs, info["clean_obs"], atol=1e-5)
        if term or trunc:
            break

    assert active_steps == list(range(10, 25))
    assert max(diffs) > 0.1
