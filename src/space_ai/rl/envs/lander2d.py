"""Custom 2D autonomous spacecraft lander Gymnasium environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from space_ai.rl.envs.sensors import N_SENSOR_CHANNELS, SensorModel
from space_ai.rl.envs.terrain import LandingSite, LunarTerrain


class Lander2DEnv(gym.Env):
    """2D spacecraft landing environment with noisy 7-channel sensor observations.

    Supports both flat-pad mode (`terrain_mode: flat`, default) and multi-site
    cratered lunar terrain (`terrain_mode: lunar`).

    Internal true state: `[x, y, vx, vy, theta, omega, fuel]`
    Sensor observation (pad-relative): `[x - target_x, y - pad_y, vx, vy, theta, omega, fuel]`
    Action vector: `[main_thrust in [0, 1], torque in [-1, 1]]`
    """

    metadata = {"render_modes": []}

    def __init__(self, env_cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        cfg = env_cfg or {}
        self.dt = float(cfg.get("dt", 0.02))
        self.gravity = float(cfg.get("gravity", 1.62))
        self.max_steps = int(cfg.get("max_steps", 1000))
        self.initial_altitude = float(cfg.get("initial_altitude", 40.0))
        self.initial_x_range = tuple(float(v) for v in cfg.get("initial_x_range", [-12.0, 12.0]))
        self.initial_vx_range = tuple(float(v) for v in cfg.get("initial_vx_range", [-2.0, 2.0]))
        self.initial_vy_range = tuple(float(v) for v in cfg.get("initial_vy_range", [-3.0, 0.0]))
        self.initial_theta_range = tuple(
            float(v) for v in cfg.get("initial_theta_range", [-0.25, 0.25])
        )
        self.initial_omega_range = tuple(
            float(v) for v in cfg.get("initial_omega_range", [-0.2, 0.2])
        )
        self.initial_fuel = float(cfg.get("initial_fuel", 100.0))
        self.main_thrust_accel = float(cfg.get("main_thrust_accel", 6.0))
        self.torque_accel = float(cfg.get("torque_accel", 2.5))
        self.fuel_burn_rate = float(cfg.get("fuel_burn_rate", 0.15))
        self.pad_half_width = float(cfg.get("pad_half_width", 2.5))
        self.world_half_width = float(cfg.get("world_half_width", 40.0))
        self.world_max_y = float(cfg.get("world_max_y", 80.0))
        self.v_max = float(cfg.get("v_max", 1.5))
        self.theta_max = float(cfg.get("theta_max", 0.25))
        self.max_terrain_slope = float(cfg.get("max_terrain_slope", 0.30))

        self.terrain_mode = str(cfg.get("terrain_mode", "flat")).lower()
        self.allowed_sites = cfg.get("landing_sites")
        self.default_site = cfg.get("default_site")
        self.terrain = LunarTerrain(
            mode=self.terrain_mode,
            world_half_width=self.world_half_width,
        )

        noise_std = tuple(
            float(v) for v in cfg.get("sensor_noise_std", [0.15, 0.15, 0.08, 0.08, 0.02, 0.03, 0.2])
        )
        self.sensor_model = SensorModel(noise_std=noise_std)

        self.action_space = spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        obs_high = np.array(
            [100.0, 120.0, 50.0, 50.0, np.pi * 2.0, 20.0, 200.0],
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-obs_high,
            high=obs_high,
            shape=(N_SENSOR_CHANNELS,),
            dtype=np.float32,
        )

        self.state = np.zeros(N_SENSOR_CHANNELS, dtype=np.float64)
        self.current_site: LandingSite = self.terrain.get_site(self.default_site)
        self.step_count = 0
        self.prev_shaping: float | None = None

    def _pad_relative_state(self, s: np.ndarray) -> np.ndarray:
        """Express world state relative to the target landing site `(target_x, pad_y)`."""
        rel = s.copy()
        rel[0] = s[0] - self.current_site.target_x
        rel[1] = s[1] - self.current_site.pad_y
        return rel

    def _compute_shaping(self, s: np.ndarray) -> float:
        rel = self._pad_relative_state(s)
        x_rel, y_rel, vx, vy, theta, omega, _ = rel
        speed = float(np.hypot(vx, vy))
        pad_align = 2.0 * abs(float(x_rel)) + 0.8 * abs(float(y_rel))
        flare = 15.0 * float(
            np.exp(-((x_rel / max(self.pad_half_width, 1.0)) ** 2))
            * np.exp(-max(0.0, y_rel) / 8.0)
        )
        return (
            -pad_align
            - 1.2 * speed
            - 3.0 * abs(float(theta))
            - 0.5 * abs(float(omega))
            + flare
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        rng = self.np_random

        site_opt = options.get("site_id") if options else None
        if site_opt is not None:
            self.current_site = self.terrain.get_site(str(site_opt))
        elif self.default_site is not None:
            self.current_site = self.terrain.get_site(str(self.default_site))
        else:
            self.current_site = self.terrain.sample_site(rng, allowed_sites=self.allowed_sites)

        dx_offset = float(rng.uniform(*self.initial_x_range))
        x = float(
            np.clip(
                self.current_site.target_x + dx_offset,
                -self.world_half_width + 4.0,
                self.world_half_width - 4.0,
            )
        )
        y = self.current_site.pad_y + self.initial_altitude
        vx = float(rng.uniform(*self.initial_vx_range))
        vy = float(rng.uniform(*self.initial_vy_range))
        theta = float(rng.uniform(*self.initial_theta_range))
        omega = float(rng.uniform(*self.initial_omega_range))
        fuel = self.initial_fuel

        self.state = np.array([x, y, vx, vy, theta, omega, fuel], dtype=np.float64)
        self.step_count = 0
        self.prev_shaping = self._compute_shaping(self.state)

        rel_state = self._pad_relative_state(self.state)
        obs = self.sensor_model.measure(rel_state, rng)
        ground_y = self.terrain.height_at(x)
        info = {
            "true_state": self.state.copy(),
            "rel_state": rel_state.copy(),
            "clean_obs": self.sensor_model.ideal_measurement(rel_state),
            "site_id": self.current_site.site_id,
            "target_x": self.current_site.target_x,
            "pad_y": self.current_site.pad_y,
            "terrain_y": ground_y,
            "terrain_slope": self.terrain.slope_at(x),
            "landed": False,
            "crashed": False,
            "out_of_bounds": False,
            "impact_velocity": 0.0,
            "fuel_used": 0.0,
            "last_action": np.zeros(2, dtype=np.float32),
        }
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32)
        main_thrust = float(np.clip(act[0], 0.0, 1.0))
        torque = float(np.clip(act[1], -1.0, 1.0))

        x, y, vx, vy, theta, omega, fuel = self.state
        eff_thrust = main_thrust if fuel > 0.0 else 0.0

        # Explicit Euler dynamics (theta = 0 upright; +theta tilts CCW)
        ax = -eff_thrust * self.main_thrust_accel * np.sin(theta)
        ay = eff_thrust * self.main_thrust_accel * np.cos(theta) - self.gravity
        alpha = torque * self.torque_accel

        vx_next = vx + ax * self.dt
        vy_next = vy + ay * self.dt
        x_next = x + vx_next * self.dt
        y_next = y + vy_next * self.dt
        omega_next = omega + alpha * self.dt
        theta_next = float(
            np.arctan2(
                np.sin(theta + omega_next * self.dt),
                np.cos(theta + omega_next * self.dt),
            )
        )

        burn = self.fuel_burn_rate * eff_thrust * (self.dt / 0.02)
        fuel_next = max(0.0, fuel - burn)

        self.step_count += 1
        terminated = False
        truncated = False
        landed = False
        crashed = False
        out_of_bounds = False
        impact_velocity = 0.0

        ground_y = self.terrain.height_at(x_next)
        slope = self.terrain.slope_at(x_next)
        reward_extra = 0.0

        if abs(x_next) > self.world_half_width or y_next > self.world_max_y:
            terminated = True
            out_of_bounds = True
            impact_velocity = float(np.hypot(vx_next, vy_next))
            reward_extra = -100.0
        elif y_next <= ground_y:
            y_next = ground_y
            impact_velocity = float(np.hypot(vx_next, vy_next))
            pad_hw = (
                self.current_site.pad_half_width
                if self.terrain_mode == "lunar"
                else self.pad_half_width
            )
            on_pad = abs(x_next - self.current_site.target_x) <= pad_hw
            flat_ground = abs(slope) <= self.max_terrain_slope
            soft_vy = abs(vy_next) <= self.v_max
            soft_vx = abs(vx_next) <= self.v_max
            upright = abs(theta_next) <= self.theta_max
            terminated = True
            if on_pad and flat_ground and soft_vy and soft_vx and upright:
                landed = True
                reward_extra = 100.0
            else:
                crashed = True
                dx_err = abs(x_next - self.current_site.target_x)
                reward_extra = max(-100.0, -15.0 - 5.0 * impact_velocity - 4.0 * dx_err)
        elif self.step_count >= self.max_steps:
            truncated = True

        self.state = np.array(
            [x_next, y_next, vx_next, vy_next, theta_next, omega_next, fuel_next],
            dtype=np.float64,
        )

        shaping = self._compute_shaping(self.state)
        reward = 0.0
        if self.prev_shaping is not None:
            reward += shaping - self.prev_shaping
        self.prev_shaping = shaping
        reward -= 0.05  # mild time penalty prevents hovering indefinitely
        reward -= 0.05 * eff_thrust
        reward -= 0.01 * abs(torque)
        reward += reward_extra

        rel_state = self._pad_relative_state(self.state)
        obs = self.sensor_model.measure(rel_state, self.np_random)
        info = {
            "true_state": self.state.copy(),
            "rel_state": rel_state.copy(),
            "clean_obs": self.sensor_model.ideal_measurement(rel_state),
            "site_id": self.current_site.site_id,
            "target_x": self.current_site.target_x,
            "pad_y": self.current_site.pad_y,
            "terrain_y": ground_y,
            "terrain_slope": slope,
            "landed": landed,
            "crashed": crashed,
            "out_of_bounds": out_of_bounds,
            "impact_velocity": impact_velocity,
            "fuel_used": float(self.initial_fuel - fuel_next),
            "last_action": np.array([eff_thrust, torque], dtype=np.float32),
        }
        return obs, float(reward), terminated, truncated, info
