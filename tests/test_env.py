"""Unit tests for Lander2DEnv determinism, physics, and termination."""

from __future__ import annotations

import numpy as np

from space_ai.rl.envs.lander2d import Lander2DEnv


def test_env_deterministic_given_seed() -> None:
    env_a = Lander2DEnv()
    env_b = Lander2DEnv()

    obs_a, info_a = env_a.reset(seed=123)
    obs_b, info_b = env_b.reset(seed=123)
    np.testing.assert_allclose(obs_a, obs_b)
    np.testing.assert_allclose(info_a["true_state"], info_b["true_state"])

    rng = np.random.default_rng(9)
    for _ in range(50):
        action = rng.uniform([0.0, -1.0], [1.0, 1.0]).astype(np.float32)
        oa, ra, ta, tra, ia = env_a.step(action)
        ob, rb, tb, trb, ib = env_b.step(action)
        np.testing.assert_allclose(oa, ob)
        assert ra == rb
        assert ta == tb
        assert tra == trb
        np.testing.assert_allclose(ia["true_state"], ib["true_state"])
        if ta or tra:
            break


def test_env_freefall_hits_ground_and_burns_no_fuel() -> None:
    env = Lander2DEnv({"initial_altitude": 10.0, "max_steps": 500})
    env.reset(seed=0)
    action = np.array([0.0, 0.0], dtype=np.float32)
    terminated = False
    truncated = False
    info = {}
    for _ in range(500):
        _, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            break
    assert terminated
    assert not truncated
    assert info["crashed"] or info["landed"]
    assert info["fuel_used"] == 0.0
