"""Fallback state estimation strategies when a sensor fault is flagged."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from space_ai.rl.envs.sensors import N_SENSOR_CHANNELS


class FallbackEstimator(ABC):
    """Base interface for sensor fallback state estimators."""

    @abstractmethod
    def reset(self, initial_obs: np.ndarray) -> np.ndarray:
        """Initialize estimator state from the first observation."""

    @abstractmethod
    def estimate(
        self,
        obs: np.ndarray,
        last_action: np.ndarray,
        flag: bool,
        channel_flags: np.ndarray,
    ) -> np.ndarray:
        """Return sanitized observation given raw reading and fault flags."""


class NoFallback(FallbackEstimator):
    """Pass-through estimator (Arm A0 baseline)."""

    def reset(self, initial_obs: np.ndarray) -> np.ndarray:
        return np.asarray(initial_obs, dtype=np.float32).copy()

    def estimate(
        self,
        obs: np.ndarray,
        last_action: np.ndarray,
        flag: bool,
        channel_flags: np.ndarray,
    ) -> np.ndarray:
        return np.asarray(obs, dtype=np.float32).copy()


class HoldLastGoodFallback(FallbackEstimator):
    """Replace flagged channels with their last unflagged readings."""

    def __init__(self) -> None:
        self._last_good = np.zeros(N_SENSOR_CHANNELS, dtype=np.float32)

    def reset(self, initial_obs: np.ndarray) -> np.ndarray:
        self._last_good = np.asarray(initial_obs, dtype=np.float32).copy()
        return self._last_good.copy()

    def estimate(
        self,
        obs: np.ndarray,
        last_action: np.ndarray,
        flag: bool,
        channel_flags: np.ndarray,
    ) -> np.ndarray:
        raw = np.asarray(obs, dtype=np.float32)
        if not flag:
            self._last_good = raw.copy()
            return raw.copy()

        mask = np.asarray(channel_flags, dtype=bool)
        if not np.any(mask):
            return self._last_good.copy()

        out = raw.copy()
        out[mask] = self._last_good[mask]
        self._last_good[~mask] = raw[~mask]
        return out


class DynamicsEstimatorFallback(FallbackEstimator):
    """Kalman-like dynamics predictor using known 2D lander Euler equations.

    Unflagged channels update the state estimate with gain `alpha`; flagged
    channels rely strictly on the forward dynamics prediction from `last_action`.
    """

    def __init__(
        self,
        env_cfg: dict[str, Any] | None = None,
        process_noise: float = 0.05,
        measurement_noise: float = 0.25,
    ) -> None:
        cfg = env_cfg or {}
        self.dt = float(cfg.get("dt", 0.02))
        self.gravity = float(cfg.get("gravity", 1.62))
        self.main_thrust_accel = float(cfg.get("main_thrust_accel", 6.0))
        self.torque_accel = float(cfg.get("torque_accel", 2.5))
        self.fuel_burn_rate = float(cfg.get("fuel_burn_rate", 0.15))

        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self._x_hat = np.zeros(N_SENSOR_CHANNELS, dtype=np.float64)
        self._p = np.ones(N_SENSOR_CHANNELS, dtype=np.float64) * 0.2

    def reset(self, initial_obs: np.ndarray) -> np.ndarray:
        self._x_hat = np.asarray(initial_obs, dtype=np.float64).copy()
        self._p = np.ones(N_SENSOR_CHANNELS, dtype=np.float64) * 0.2
        return self._x_hat.astype(np.float32)

    def _predict(self, last_action: np.ndarray) -> np.ndarray:
        act = np.asarray(last_action, dtype=np.float64)
        thrust = float(np.clip(act[0], 0.0, 1.0))
        torque = float(np.clip(act[1], -1.0, 1.0))

        x, y, vx, vy, theta, omega, fuel = self._x_hat
        eff_thrust = thrust if fuel > 0.0 else 0.0

        ax = -eff_thrust * self.main_thrust_accel * np.sin(theta)
        ay = eff_thrust * self.main_thrust_accel * np.cos(theta) - self.gravity
        alpha = torque * self.torque_accel

        vx_n = vx + ax * self.dt
        vy_n = vy + ay * self.dt
        x_n = x + vx_n * self.dt
        y_n = max(0.0, y + vy_n * self.dt)
        omega_n = omega + alpha * self.dt
        theta_n = float(
            np.arctan2(np.sin(theta + omega_n * self.dt), np.cos(theta + omega_n * self.dt))
        )
        fuel_n = max(0.0, fuel - self.fuel_burn_rate * eff_thrust * (self.dt / 0.02))

        return np.array([x_n, y_n, vx_n, vy_n, theta_n, omega_n, fuel_n], dtype=np.float64)

    def estimate(
        self,
        obs: np.ndarray,
        last_action: np.ndarray,
        flag: bool,
        channel_flags: np.ndarray,
    ) -> np.ndarray:
        pred = self._predict(last_action)
        self._p = np.minimum(self._p + self.q, 5.0)

        raw = np.asarray(obs, dtype=np.float64)
        mask = (
            np.asarray(channel_flags, dtype=bool)
            if flag
            else np.zeros(N_SENSOR_CHANNELS, dtype=bool)
        )
        if flag and not np.any(mask):
            mask[:] = True

        # Scalar per-channel Kalman update only on unflagged channels
        for i in range(N_SENSOR_CHANNELS):
            if mask[i]:
                self._x_hat[i] = pred[i]
            else:
                k_gain = self._p[i] / (self._p[i] + self.r)
                self._x_hat[i] = pred[i] + k_gain * (raw[i] - pred[i])
                self._p[i] = (1.0 - k_gain) * self._p[i]

        return self._x_hat.astype(np.float32)


def build_fallback(
    strategy: str,
    env_cfg: dict[str, Any] | None = None,
    fallback_cfg: dict[str, Any] | None = None,
) -> FallbackEstimator:
    """Factory for fallback estimators."""
    name = strategy.lower()
    cfg = fallback_cfg or {}
    if name in {"none", "flag_in_obs"}:
        return NoFallback()
    if name == "hold_last_good":
        return HoldLastGoodFallback()
    if name == "dynamics_estimate":
        return DynamicsEstimatorFallback(
            env_cfg=env_cfg,
            process_noise=float(cfg.get("kalman_process_noise", 0.05)),
            measurement_noise=float(cfg.get("kalman_measurement_noise", 0.25)),
        )
    raise ValueError(f"Unknown fallback strategy: '{strategy}'")
