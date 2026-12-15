"""7-channel spacecraft sensor model y = h(state) + noise."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CHANNEL_NAMES: tuple[str, ...] = ("x", "y", "vx", "vy", "theta", "omega", "fuel")
N_SENSOR_CHANNELS: int = len(CHANNEL_NAMES)


@dataclass
class SensorModel:
    """Observation model mapping true lander state to noisy sensor readings."""

    noise_std: tuple[float, ...] = (0.15, 0.15, 0.08, 0.08, 0.02, 0.03, 0.2)
    _noise_arr: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        arr = np.asarray(self.noise_std, dtype=np.float32)
        if arr.shape != (N_SENSOR_CHANNELS,):
            raise ValueError(
                f"Expected {N_SENSOR_CHANNELS} sensor noise std values, got {arr.shape}"
            )
        self._noise_arr = arr

    def ideal_measurement(self, state: np.ndarray) -> np.ndarray:
        """Compute noiseless sensor vector `h(state)`."""
        s = np.asarray(state, dtype=np.float32)
        if s.shape != (N_SENSOR_CHANNELS,):
            raise ValueError(f"Expected state shape ({N_SENSOR_CHANNELS},), got {s.shape}")
        return s.copy()

    def measure(self, state: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return noisy sensor readings `y = h(state) + N(0, sigma)`."""
        clean = self.ideal_measurement(state)
        noise = rng.normal(loc=0.0, scale=self._noise_arr).astype(np.float32)
        obs = clean + noise
        obs[6] = max(0.0, float(obs[6]))  # fuel reading cannot be negative
        return obs.astype(np.float32)
