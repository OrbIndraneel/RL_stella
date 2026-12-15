#!/usr/bin/env python
"""Export real lunar Lander2DEnv rollouts, terrain/craters, and Kaggle metrics for the 3D web showcase.

Usage:
  python tools/export_web_data.py
  python tools/export_web_data.py --outputs-dir outputs/kaggle --ppo-steps 16000
"""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from space_ai.common.config import load_config
from space_ai.common.io import ensure_dir, load_json
from space_ai.common.paths import outputs_dir, project_root
from space_ai.common.seed import set_seed
from space_ai.fault_aware.detector_wrapper import DetectorWrapper, train_simulator_detector
from space_ai.fault_aware.fallback import build_fallback
from space_ai.rl.envs.lander2d import Lander2DEnv
from space_ai.rl.envs.sensors import CHANNEL_NAMES, N_SENSOR_CHANNELS
from space_ai.rl.envs.terrain import LUNAR_SITES, LunarTerrain
from space_ai.rl.faults import VALID_FAULT_TYPES, FaultInjectorWrapper


def _classify_penalty_reason(
    last_state: np.ndarray,
    info: dict[str, Any],
    env_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Identify the exact terminal outcome and violated lunar safety constraint."""
    x, y, vx, vy, theta, _, _ = [float(v) for v in last_state]
    target_x = float(info.get("target_x", 0.0))
    slope = float(info.get("terrain_slope", 0.0))
    pad_hw = float(env_cfg.get("pad_half_width", 2.5))
    v_max = float(env_cfg.get("v_max", 1.5))
    theta_max = float(env_cfg.get("theta_max", 0.25))
    max_slope = float(env_cfg.get("max_terrain_slope", 0.30))

    if info.get("landed", False):
        return {
            "outcome": "soft_landing",
            "penalty": 100.0,
            "headline": "+100.0 SOFT LANDING",
            "reasons": [
                f"Touchdown on {info.get('site_id', 'pad')} (|dx|={abs(x - target_x):.2f} m, |vy|={abs(vy):.2f} m/s)."
            ],
        }
    if info.get("out_of_bounds", False):
        return {
            "outcome": "out_of_bounds",
            "penalty": -100.0,
            "headline": "-100.0 OUT OF BOUNDS PENALTY",
            "reasons": [f"Exited lunar corridor (x={x:.2f} m, y={y:.2f} m)."],
        }
    if info.get("crashed", False):
        reasons: list[str] = []
        dx = abs(x - target_x)
        if dx > pad_hw:
            reasons.append(
                f"Missed pad ({info.get('site_id', '')}): |dx| = {dx:.2f} m > {pad_hw:.2f} m"
            )
        if abs(slope) > max_slope:
            reasons.append(
                f"Crater/ridge slope hazard: |slope| = {abs(slope):.2f} > {max_slope:.2f}"
            )
        if abs(vy) > v_max:
            reasons.append(f"Hard vertical impact: |vy| = {abs(vy):.2f} m/s > {v_max:.2f} m/s")
        if abs(vx) > v_max:
            reasons.append(f"Excess lateral speed: |vx| = {abs(vx):.2f} m/s > {v_max:.2f} m/s")
        if abs(theta) > theta_max:
            reasons.append(
                f"Attitude tip-over: |theta| = {abs(theta):.2f} rad > {theta_max:.2f} rad"
            )
        if not reasons:
            reasons.append("Hard touchdown outside safe envelope.")
        return {
            "outcome": "crashed",
            "penalty": -100.0,
            "headline": "-100.0 CRASH PENALTY",
            "reasons": reasons,
        }
    return {
        "outcome": "timeout",
        "penalty": 0.0,
        "headline": "EPISODE TRUNCATED (MAX STEPS)",
        "reasons": ["Reached episode step limit without touchdown."],
    }


class _ReferencePDController:
    """Closed-loop PD landing controller wrapped with SB3 `.predict(obs)` API for local demo."""

    def __init__(self, env_cfg: dict[str, Any]) -> None:
        self.g = float(env_cfg.get("gravity", 1.62))
        self.a_main = float(env_cfg.get("main_thrust_accel", 6.0))

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        x_rel, y_rel, vx, vy, theta, omega, _ = [float(v) for v in np.asarray(obs).ravel()[:7]]
        target_vy = -np.clip(0.22 * y_rel + 0.70, 0.70, 3.8)
        target_vx = -np.clip(0.32 * x_rel, -2.8, 2.8)
        target_theta = np.clip(-0.20 * (target_vx - vx), -0.35, 0.35)

        hover = self.g / max(1e-3, self.a_main * max(0.3, np.cos(theta)))
        thrust = float(np.clip(hover + 0.45 * (target_vy - vy), 0.0, 1.0))
        torque = float(np.clip(3.2 * (target_theta - theta) - 1.1 * omega, -1.0, 1.0))
        return np.array([thrust, torque], dtype=np.float32), None


def _discover_trained_policy(search_root: Path) -> tuple[PPO | None, VecNormalize | None, str]:
    """Look for an existing trained clean PPO policy under `search_root`."""
    if not search_root.exists():
        return None, None, "none"
    candidates = sorted(search_root.rglob("final_model.zip"))
    for p in candidates:
        if "flag" in str(p).lower():
            continue
        vn_path = p.parent / "vec_normalize.pkl"
        model = PPO.load(str(p), device="cpu")
        vn = None
        if vn_path.exists():
            dummy = DummyVecEnv([lambda: Monitor(Lander2DEnv({"terrain_mode": "lunar"}))])
            vn = VecNormalize.load(str(vn_path), dummy)
            vn.training = False
            vn.norm_reward = False
        return model, vn, str(p)
    return None, None, "none"


def _train_demo_checkpoints(
    env_cfg: dict[str, Any],
    total_steps: int,
    seed: int = 0,
) -> tuple[dict[str, tuple[Any, VecNormalize | None]], DetectorWrapper]:
    """Train local CPU early/mid PPO snapshots + calibrate DetectorWrapper on lunar landings."""
    set_seed(seed)

    def _make() -> Monitor:
        return Monitor(Lander2DEnv(env_cfg))

    vec_env = VecNormalize(DummyVecEnv([_make]), norm_obs=True, norm_reward=True, clip_obs=10.0)
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.005,
        policy_kwargs={"net_arch": [64, 64]},
        seed=seed,
        device="cpu",
        verbose=0,
    )

    s1 = max(2048, total_steps // 3)
    s2 = max(2048, total_steps - s1)
    stage_steps = [("early", s1), ("mid", s2)]

    tmp_dir = ensure_dir(project_root() / "build" / "web_demo_ckpt")
    stages: dict[str, tuple[Any, VecNormalize | None]] = {}
    cum = 0
    for name, delta in stage_steps:
        model.learn(total_timesteps=delta, reset_num_timesteps=(cum == 0))
        cum += delta
        m_path = tmp_dir / f"ppo_{name}.zip"
        vn_path = tmp_dir / f"vn_{name}.pkl"
        model.save(str(m_path))
        vec_env.save(str(vn_path))

        loaded_m = PPO.load(str(m_path), device="cpu")
        dummy = DummyVecEnv([_make])
        loaded_vn = VecNormalize.load(str(vn_path), dummy)
        loaded_vn.training = False
        loaded_vn.norm_reward = False
        stages[name] = (loaded_m, loaded_vn)

    vec_env.close()

    ref_ctrl = _ReferencePDController(env_cfg)
    stages["converged"] = (ref_ctrl, None)

    clean_seqs: list[np.ndarray] = []
    env = Lander2DEnv(env_cfg)
    site_ids = list(LUNAR_SITES.keys())
    for ep in range(20):
        obs, _ = env.reset(seed=100 + ep, options={"site_id": site_ids[ep % len(site_ids)]})
        seq = [obs.copy()]
        done = False
        while not done:
            act, _ = ref_ctrl.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(act)
            seq.append(obs.copy())
            done = term or trunc
        clean_seqs.append(np.stack(seq, axis=0))

    det_cfg = {
        "model_name": "lstm_ae",
        "window_size": 24,
        "hidden_size": 32,
        "latent_dim": 16,
        "num_layers": 1,
        "epochs": 10,
        "batch_size": 64,
        "lr": 0.001,
        "target_far": 0.02,
        "smoothing_window": 3,
        "channel_threshold_quantile": 0.97,
    }
    detector = train_simulator_detector(
        clean_train_seqs=clean_seqs[:16],
        clean_val_seqs=clean_seqs[16:],
        detector_cfg=det_cfg,
        seed=seed,
    )
    return stages, detector


def _record_episode(
    site_id: str,
    arm: str,
    fault_type: str,
    severity: str,
    model: Any,
    vec_norm: VecNormalize | None,
    detector: DetectorWrapper | None,
    env_cfg: dict[str, Any],
    faults_cfg: dict[str, Any],
    seed: int = 42,
    frame_stride: int = 2,
) -> dict[str, Any]:
    """Run one real lunar Lander2DEnv episode and record step-by-step trajectory."""
    base_env = Lander2DEnv(env_cfg)
    has_fault = fault_type != "none"
    env = FaultInjectorWrapper(
        base_env,
        faults_cfg=faults_cfg,
        enabled=has_fault,
        forced_fault_type=fault_type if has_fault else None,
        forced_severity=severity if has_fault else None,
        episode_prob=1.0 if has_fault else 0.0,
    )

    arm_map = {
        "A0": ("none", "none"),
        "A1": ("oracle", "hold_last_good"),
        "A2": ("learned", "hold_last_good"),
        "A3": ("learned", "dynamics_estimate"),
    }
    det_mode, fb_mode = arm_map[arm]
    fallback = build_fallback(
        fb_mode,
        env_cfg=env_cfg,
        fallback_cfg={"kalman_process_noise": 0.05, "kalman_measurement_noise": 0.25},
    )

    obs, info = env.reset(seed=seed, options={"site_id": site_id})
    if detector is not None:
        detector.reset()
    est_obs = fallback.reset(obs)
    last_action = np.zeros(2, dtype=np.float32)

    all_frames: list[dict[str, Any]] = []
    cum_reward = 0.0
    done = False
    step = 0

    while not done:
        true_state = np.asarray(info["true_state"], dtype=np.float64)
        true_active = bool(info.get("fault_active", False))
        true_mask = np.asarray(info.get("fault_mask", np.zeros(N_SENSOR_CHANNELS)), dtype=np.int64)

        if det_mode == "none":
            det_score = 0.0
            flag = False
            ch_flags = np.zeros(N_SENSOR_CHANNELS, dtype=np.int64)
        elif det_mode == "oracle":
            det_score = 1.0 if true_active else 0.0
            flag = true_active
            ch_flags = true_mask
        else:
            assert detector is not None
            det_score, flag, ch_flags = detector.step(obs, last_action)

        est_obs = fallback.estimate(obs, last_action, flag, ch_flags)
        norm_obs = (
            vec_norm.normalize_obs(est_obs[None, :])[0].astype(np.float32)
            if vec_norm is not None
            else est_obs.astype(np.float32)
        )
        action, _ = model.predict(norm_obs, deterministic=True)
        next_obs, reward, term, trunc, next_info = env.step(action)
        cum_reward += float(reward)
        act_applied = np.asarray(next_info.get("last_action", action), dtype=np.float64)

        all_frames.append(
            {
                "t": step,
                "x": round(float(true_state[0]), 3),
                "y": round(float(true_state[1]), 3),
                "vx": round(float(true_state[2]), 3),
                "vy": round(float(true_state[3]), 3),
                "theta": round(float(true_state[4]), 3),
                "omega": round(float(true_state[5]), 3),
                "fuel": round(float(true_state[6]), 2),
                "thrust": round(float(act_applied[0]), 3),
                "torque": round(float(act_applied[1]), 3),
                "cum_reward": round(float(cum_reward), 2),
                "fault_active": true_active,
                "true_mask": true_mask.tolist(),
                "detected": bool(flag),
                "pred_mask": ch_flags.tolist(),
                "det_score": round(float(det_score), 3),
                "raw_y": round(float(obs[1]), 2),
                "est_y": round(float(est_obs[1]), 2),
            }
        )

        obs = next_obs
        info = next_info
        last_action = act_applied.astype(np.float32)
        done = term or trunc
        step += 1

    final_state = np.asarray(info["true_state"], dtype=np.float64)
    verdict = _classify_penalty_reason(final_state, info, env_cfg)
    terminal_frame = {
        "t": step,
        "x": round(float(final_state[0]), 3),
        "y": round(float(final_state[1]), 3),
        "vx": round(float(final_state[2]), 3),
        "vy": round(float(final_state[3]), 3),
        "theta": round(float(final_state[4]), 3),
        "omega": round(float(final_state[5]), 3),
        "fuel": round(float(final_state[6]), 2),
        "thrust": 0.0,
        "torque": 0.0,
        "cum_reward": round(float(cum_reward), 2),
        "fault_active": bool(info.get("fault_active", False)),
        "true_mask": np.asarray(
            info.get("fault_mask", np.zeros(N_SENSOR_CHANNELS)), dtype=int
        ).tolist(),
        "detected": False,
        "pred_mask": [0] * N_SENSOR_CHANNELS,
        "det_score": all_frames[-1]["det_score"] if all_frames else 0.0,
        "raw_y": round(float(obs[1]), 2),
        "est_y": round(float(est_obs[1]), 2),
    }

    frames = all_frames[:: max(1, frame_stride)] + [terminal_frame]
    return {
        "site_id": site_id,
        "arm": arm,
        "fault_type": fault_type,
        "severity": severity,
        "n_steps": step,
        "det_threshold": round(float(detector.threshold), 3) if detector is not None else 0.68,
        "impact_velocity": round(float(info.get("impact_velocity", 0.0)), 3),
        "fuel_used": round(float(info.get("fuel_used", 0.0)), 2),
        "cum_reward": round(float(cum_reward), 2),
        "verdict": verdict,
        "frames": frames,
    }


def _collect_existing_summaries(search_root: Path) -> dict[str, Any]:
    """Gather any pulled Kaggle or local run summaries under `outputs/`."""
    telemetry: list[dict[str, Any]] = []
    fault_aware: dict[str, Any] | None = None
    rl: list[dict[str, Any]] = []

    if search_root.exists():
        for p in sorted(search_root.rglob("telemetry_summary.json")):
            d = load_json(p)
            telemetry.append(
                {
                    "model": d.get("model"),
                    "n_channels": len(d.get("channels", [])),
                    "aggregate": d.get("aggregate", {}),
                    "source": str(p.relative_to(project_root())),
                }
            )
        for p in sorted(search_root.rglob("rl_summary.json")):
            d = load_json(p)
            rl.append(
                {
                    "mode": d.get("mode"),
                    "aggregate": d.get("aggregate", {}),
                    "source": str(p.relative_to(project_root())),
                }
            )
        fa_files = sorted(search_root.rglob("experiment_results.json"))
        if fa_files:
            d = load_json(fa_files[-1])
            fault_aware = {
                "arm_summary": d.get("arm_summary", {}),
                "paired_vs_A0": d.get("paired_vs_A0", {}),
                "source": str(fa_files[-1].relative_to(project_root())),
            }

    return {"telemetry": telemetry, "rl": rl, "fault_aware": fault_aware}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", type=str, default=None)
    ap.add_argument("--ppo-steps", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rl_cfg = load_config("configs/rl/ppo_lander_lunar.yaml")
    faults_cfg = load_config("configs/rl/faults.yaml")
    env_cfg = deepcopy(rl_cfg.get("env", {}))
    env_cfg["terrain_mode"] = "lunar"

    search_root = Path(args.outputs_dir) if args.outputs_dir else outputs_dir()
    trained_m, trained_vn, model_src = _discover_trained_policy(search_root)

    stages, detector = _train_demo_checkpoints(env_cfg, total_steps=args.ppo_steps, seed=args.seed)
    if trained_m is not None:
        stages["converged"] = (
            trained_m,
            trained_vn if trained_vn is not None else stages["converged"][1],
        )

    terrain = LunarTerrain(
        mode="lunar", world_half_width=float(env_cfg.get("world_half_width", 40.0))
    )
    rollouts: dict[str, Any] = {}
    fault_choices = ["none", *VALID_FAULT_TYPES]
    arms = ["A0", "A1", "A2", "A3"]
    site_ids = list(LUNAR_SITES.keys())

    for stage_name, (m, vn) in stages.items():
        rollouts[stage_name] = {}
        for site_id in site_ids:
            rollouts[stage_name][site_id] = {}
            for arm in arms:
                rollouts[stage_name][site_id][arm] = {}
                for ft in fault_choices:
                    sev = "high" if ft in {"drift", "scale_bias", "noise_burst"} else "medium"
                    rollouts[stage_name][site_id][arm][ft] = _record_episode(
                        site_id=site_id,
                        arm=arm,
                        fault_type=ft,
                        severity=sev,
                        model=m,
                        vec_norm=vn,
                        detector=detector,
                        env_cfg=env_cfg,
                        faults_cfg=faults_cfg,
                        seed=args.seed + 3,
                        frame_stride=2,
                    )

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "policy_source": (
            model_src
            if trained_m is not None
            else f"lunar_reference_demo + early/mid_ppo_{args.ppo_steps}_steps"
        ),
        "channels": list(CHANNEL_NAMES),
        "env_limits": {
            "pad_half_width": float(env_cfg.get("pad_half_width", 2.5)),
            "v_max": float(env_cfg.get("v_max", 1.5)),
            "theta_max": float(env_cfg.get("theta_max", 0.25)),
            "max_terrain_slope": float(env_cfg.get("max_terrain_slope", 0.30)),
        },
        "terrain": terrain.profile(step=0.25),
        "rollouts": rollouts,
        "summaries": _collect_existing_summaries(search_root),
    }

    out_file = ensure_dir(project_root() / "web" / "data") / "rollouts.json"
    out_file.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Exported lunar web showcase data to {out_file}")


if __name__ == "__main__":
    main()
