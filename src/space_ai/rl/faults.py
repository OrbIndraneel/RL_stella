"""Seeded online sensor fault injection wrapper for Gymnasium environments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from space_ai.rl.envs.sensors import N_SENSOR_CHANNELS

VALID_FAULT_TYPES: tuple[str, ...] = (
    "noise_burst",
    "drift",
    "stuck_at",
    "dropout",
    "scale_bias",
)


@dataclass
class FaultSpec:
    """Active fault specification for one episode."""

    fault_type: str
    severity: str
    channels: list[int]
    onset: int
    duration: int
    params: dict[str, Any]
    drift_signs: dict[int, float]


class FaultInjectorWrapper(gym.Wrapper):
    """Injects seeded sensor faults into observations while recording ground-truth labels.

    Labels are placed strictly inside `info` (`fault_active`, `fault_mask`,
    `fault_type`, `fault_severity`) and are never exposed in the observation.
    """

    def __init__(
        self,
        env: gym.Env,
        faults_cfg: dict[str, Any] | None = None,
        enabled: bool = True,
        forced_fault_type: str | None = None,
        forced_severity: str | None = None,
        episode_prob: float | None = None,
    ) -> None:
        super().__init__(env)
        self.faults_cfg = faults_cfg or {}
        self.enabled = enabled
        self.forced_fault_type = forced_fault_type
        self.forced_severity = forced_severity
        self.episode_prob = (
            float(episode_prob)
            if episode_prob is not None
            else float(self.faults_cfg.get("episode_prob", 1.0))
        )

        self._rng = np.random.default_rng(0)
        self._step_idx = 0
        self._active_spec: FaultSpec | None = None
        self._last_valid_obs = np.zeros(N_SENSOR_CHANNELS, dtype=np.float32)
        self._stuck_values: dict[int, float] = {}

    def _sample_spec(self) -> FaultSpec | None:
        if not self.enabled:
            return None
        if float(self._rng.random()) > self.episode_prob:
            return None

        fault_types = list(self.faults_cfg.get("fault_types", VALID_FAULT_TYPES))
        fault_type = self.forced_fault_type or str(self._rng.choice(fault_types))
        if fault_type not in VALID_FAULT_TYPES:
            raise ValueError(f"Unknown fault_type: '{fault_type}'")

        severities = self.faults_cfg.get("severities", {})
        sev_names = list(severities.keys()) if severities else ["low", "medium", "high"]
        severity = self.forced_severity or str(self._rng.choice(sev_names))
        params = dict(severities.get(severity, {}))

        cand_channels = [int(c) for c in self.faults_cfg.get("channels", [0, 1, 2, 3, 4, 5])]
        n_range = self.faults_cfg.get("n_faulty_channels", [1, 2])
        min_k = min(len(cand_channels), int(n_range[0]))
        max_k = min(len(cand_channels), int(n_range[1]))
        k = int(self._rng.integers(min_k, max_k + 1)) if max_k >= min_k else 1
        chosen = sorted(int(c) for c in self._rng.choice(cand_channels, size=k, replace=False))

        onset_lo, onset_hi = [int(v) for v in self.faults_cfg.get("onset_range", [40, 320])]
        dur_lo, dur_hi = [int(v) for v in self.faults_cfg.get("duration_range", [50, 250])]
        onset = int(self._rng.integers(onset_lo, onset_hi + 1))
        duration = int(self._rng.integers(dur_lo, dur_hi + 1))

        drift_signs = {ch: float(self._rng.choice([-1.0, 1.0])) for ch in chosen}
        return FaultSpec(
            fault_type=fault_type,
            severity=severity,
            channels=chosen,
            onset=onset,
            duration=duration,
            params=params,
            drift_signs=drift_signs,
        )

    def _apply_fault(self, obs: np.ndarray, step_idx: int) -> tuple[np.ndarray, np.ndarray]:
        out = obs.astype(np.float32).copy()
        mask = np.zeros(N_SENSOR_CHANNELS, dtype=np.int64)
        spec = self._active_spec

        if spec is None or not (spec.onset <= step_idx < spec.onset + spec.duration):
            self._last_valid_obs = out.copy()
            return out, mask

        elapsed = step_idx - spec.onset
        for ch in spec.channels:
            mask[ch] = 1
            if spec.fault_type == "noise_burst":
                std = float(spec.params.get("noise_burst_std", 4.0))
                out[ch] += float(self._rng.normal(0.0, std))
            elif spec.fault_type == "drift":
                rate = float(spec.params.get("drift_rate", 0.12))
                out[ch] += spec.drift_signs[ch] * rate * float(elapsed + 1)
            elif spec.fault_type == "stuck_at":
                if ch not in self._stuck_values:
                    offset = float(spec.params.get("stuck_offset", 0.0))
                    self._stuck_values[ch] = float(self._last_valid_obs[ch]) + offset
                out[ch] = self._stuck_values[ch]
            elif spec.fault_type == "dropout":
                mode = str(spec.params.get("dropout_mode", "zero"))
                if mode == "hold":
                    out[ch] = float(self._last_valid_obs[ch])
                else:
                    out[ch] = 0.0
            elif spec.fault_type == "scale_bias":
                factor = float(spec.params.get("scale_factor", 2.0))
                out[ch] = out[ch] * factor

        return out.astype(np.float32), mask

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self._rng = np.random.default_rng(seed + 10007)
        self._step_idx = 0
        self._stuck_values = {}
        self._active_spec = self._sample_spec()
        self._last_valid_obs = obs.astype(np.float32).copy()

        corrupted, mask = self._apply_fault(obs, self._step_idx)
        info = dict(info)
        info["fault_active"] = bool(np.any(mask))
        info["fault_mask"] = mask
        info["fault_type"] = self._active_spec.fault_type if self._active_spec else None
        info["fault_severity"] = self._active_spec.severity if self._active_spec else None
        return corrupted, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._step_idx += 1
        corrupted, mask = self._apply_fault(obs, self._step_idx)
        info = dict(info)
        info["fault_active"] = bool(np.any(mask))
        info["fault_mask"] = mask
        info["fault_type"] = self._active_spec.fault_type if self._active_spec else None
        info["fault_severity"] = self._active_spec.severity if self._active_spec else None
        return corrupted, reward, terminated, truncated, info
