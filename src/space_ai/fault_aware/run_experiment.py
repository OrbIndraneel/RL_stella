"""Full 5-arm ablation experiment matrix (A0..A4) for fault-aware spacecraft control."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from space_ai.common.config import load_config
from space_ai.common.io import ensure_dir, save_json
from space_ai.common.metrics import (
    bootstrap_ci,
    compute_anomaly_metrics,
    paired_bootstrap_test,
)
from space_ai.common.paths import resolve_path
from space_ai.fault_aware.detector_wrapper import DetectorWrapper, train_simulator_detector
from space_ai.fault_aware.fallback import build_fallback
from space_ai.rl.envs.lander2d import Lander2DEnv
from space_ai.rl.envs.sensors import N_SENSOR_CHANNELS
from space_ai.rl.faults import FaultInjectorWrapper
from space_ai.rl.train import build_vec_env, train_ppo_seed

ARMS: dict[str, tuple[str, str]] = {
    "A0": ("none", "none"),
    "A1": ("oracle", "hold_last_good"),
    "A2": ("learned", "hold_last_good"),
    "A3": ("learned", "dynamics_estimate"),
    "A4": ("learned", "flag_in_obs"),
}


def _load_or_train_policy(
    rl_cfg: dict[str, Any],
    mode: str,
    policy_dir_cfg: str | None,
    fallback_dir: Path,
    timesteps: int,
    seed: int,
    resume: bool,
    logger: Any | None,
) -> tuple[PPO, VecNormalize | None]:
    """Load an existing PPO policy or train one for `mode`."""
    if policy_dir_cfg:
        pdir = resolve_path(policy_dir_cfg)
        model_path = pdir / f"seed_{seed}" / "final_model.zip"
        if not model_path.exists():
            model_path = pdir / "final_model.zip"
        vn_path = model_path.parent / "vec_normalize.pkl"
        if model_path.exists():
            model = PPO.load(str(model_path), device="cpu")
            vn = None
            if vn_path.exists():
                dummy = build_vec_env(
                    {**rl_cfg, "mode": mode},
                    seed=seed,
                    n_envs=1,
                    use_vec_normalize=False,
                    training=False,
                )
                vn = VecNormalize.load(str(vn_path), dummy)
                vn.training = False
                vn.norm_reward = False
            return model, vn

    seed_dir = ensure_dir(fallback_dir / f"seed_{seed}")
    final_model = seed_dir / "final_model.zip"
    vn_file = seed_dir / "vec_normalize.pkl"
    if not final_model.exists():
        train_cfg = deepcopy(rl_cfg)
        train_cfg["mode"] = mode
        train_cfg.setdefault("faults", {})["enabled"] = mode in {"robust", "flag_in_obs"}
        train_cfg.setdefault("train", {})["total_timesteps"] = timesteps
        train_cfg["train"]["n_envs"] = (
            1 if timesteps <= 20000 else int(train_cfg["train"].get("n_envs", 4))
        )
        train_cfg["train"]["n_steps"] = min(
            int(train_cfg["train"].get("n_steps", 2048)), max(128, timesteps // 4)
        )
        train_cfg.setdefault("eval", {})["n_episodes"] = 3
        train_ppo_seed(train_cfg, seed=seed, seed_dir=seed_dir, resume=resume, logger=logger)

    model = PPO.load(str(final_model), device="cpu")
    vn = None
    if vn_file.exists():
        dummy = build_vec_env(
            {**rl_cfg, "mode": mode}, seed=seed, n_envs=1, use_vec_normalize=False, training=False
        )
        vn = VecNormalize.load(str(vn_file), dummy)
        vn.training = False
        vn.norm_reward = False
    return model, vn


def _normalize_obs(obs: np.ndarray, vec_norm: VecNormalize | None) -> np.ndarray:
    if vec_norm is None:
        return obs.astype(np.float32)
    return vec_norm.normalize_obs(obs[None, :])[0].astype(np.float32)


def _collect_clean_rollouts(
    model: PPO,
    vec_norm: VecNormalize | None,
    env_cfg: dict[str, Any],
    n_episodes: int,
    seed: int,
) -> list[np.ndarray]:
    env = Lander2DEnv(env_cfg)
    seqs: list[np.ndarray] = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 1000 + ep)
        ep_obs = [obs.copy()]
        done = False
        while not done:
            norm = _normalize_obs(obs, vec_norm)
            action, _ = model.predict(norm, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            ep_obs.append(obs.copy())
            done = term or trunc
        seqs.append(np.stack(ep_obs, axis=0))
    return seqs


def _evaluate_arm_cell(
    arm: str,
    model: PPO,
    vec_norm: VecNormalize | None,
    detector: DetectorWrapper | None,
    env_cfg: dict[str, Any],
    faults_cfg: dict[str, Any],
    fallback_cfg: dict[str, Any],
    fault_type: str,
    severity: str,
    seed: int,
    n_episodes: int,
) -> dict[str, Any]:
    detector_mode, fallback_mode = ARMS[arm]
    base_env = Lander2DEnv(env_cfg)
    env = FaultInjectorWrapper(
        base_env,
        faults_cfg=faults_cfg,
        enabled=True,
        forced_fault_type=fault_type,
        forced_severity=severity,
        episode_prob=1.0,
    )
    fallback = build_fallback(fallback_mode, env_cfg=env_cfg, fallback_cfg=fallback_cfg)

    ep_success: list[float] = []
    ep_impact_vel: list[float] = []
    ep_fuel: list[float] = []
    all_true_labels: list[np.ndarray] = []
    all_pred_flags: list[np.ndarray] = []

    for ep in range(n_episodes):
        ep_seed = seed * 10000 + ep
        obs, info = env.reset(seed=ep_seed)
        if detector is not None:
            detector.reset()
        est_obs = fallback.reset(obs)
        last_action = np.zeros(2, dtype=np.float32)

        ep_true: list[int] = []
        ep_pred: list[int] = []

        done = False
        while not done:
            true_active = bool(info.get("fault_active", False))
            true_mask = np.asarray(
                info.get("fault_mask", np.zeros(N_SENSOR_CHANNELS)), dtype=np.int64
            )

            if detector_mode == "none":
                flag = False
                ch_flags = np.zeros(N_SENSOR_CHANNELS, dtype=np.int64)
            elif detector_mode == "oracle":
                flag = true_active
                ch_flags = true_mask
            elif detector_mode == "learned":
                assert detector is not None
                _, flag, ch_flags = detector.step(obs, last_action)
            else:
                raise ValueError(f"Unknown detector_mode '{detector_mode}'")

            ep_true.append(1 if true_active else 0)
            ep_pred.append(1 if flag else 0)

            est_obs = fallback.estimate(obs, last_action, flag, ch_flags)
            if fallback_mode == "flag_in_obs":
                policy_input = np.concatenate([est_obs, ch_flags.astype(np.float32)], axis=0)
            else:
                policy_input = est_obs

            norm_in = _normalize_obs(policy_input, vec_norm)
            action, _ = model.predict(norm_in, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            last_action = np.asarray(info.get("last_action", action), dtype=np.float32)
            done = term or trunc

        ep_success.append(1.0 if info.get("landed", False) else 0.0)
        ep_impact_vel.append(float(info.get("impact_velocity", 0.0)))
        ep_fuel.append(float(info.get("fuel_used", 0.0)))
        all_true_labels.append(np.asarray(ep_true, dtype=np.int64))
        all_pred_flags.append(np.asarray(ep_pred, dtype=np.int64))

    yt = np.concatenate(all_true_labels)
    yp = np.concatenate(all_pred_flags)
    det_metrics = compute_anomaly_metrics(yt, yp)

    return {
        "arm": arm,
        "fault_type": fault_type,
        "severity": severity,
        "seed": seed,
        "n_episodes": n_episodes,
        "ep_success": ep_success,
        "ep_impact_vel": ep_impact_vel,
        "ep_fuel": ep_fuel,
        "success_rate": float(np.mean(ep_success)),
        "mean_impact_velocity": float(np.mean(ep_impact_vel)),
        "mean_fuel_used": float(np.mean(ep_fuel)),
        "detector": {
            "precision": det_metrics["strict"]["precision"],
            "recall": det_metrics["strict"]["recall"],
            "f1": det_metrics["strict"]["f1"],
            "far": det_metrics["strict"]["far"],
            "mean_latency": det_metrics["event_wise"]["mean_latency"],
        },
    }


def run_experiment(
    cfg: dict[str, Any],
    out_dir: Path,
    resume: bool = False,
    logger: Any | None = None,
) -> dict[str, Any]:
    """CLI handler for `fault_aware.run` ablation matrix."""
    rl_cfg = load_config(cfg.get("rl_config", "configs/rl/ppo_lander.yaml"))
    faults_cfg = load_config(cfg.get("faults_config", "configs/rl/faults.yaml"))
    env_cfg = rl_cfg.get("env", {})
    det_cfg = cfg.get("detector", {})
    fb_cfg = cfg.get("fallback", {})
    exp_cfg = cfg.get("experiment", {})

    arms = list(exp_cfg.get("arms", ["A0", "A1", "A2", "A3", "A4"]))
    fault_types = list(exp_cfg.get("fault_types", faults_cfg.get("fault_types", [])))
    severities = list(exp_cfg.get("severities", ["low", "medium", "high"]))
    seeds = [int(s) for s in exp_cfg.get("seeds", [0, 1, 2, 3, 4])]
    eval_episodes = int(exp_cfg.get("eval_episodes", 100))
    n_boot = int(exp_cfg.get("bootstrap_resamples", 1000))
    rl_steps = int(exp_cfg.get("rl_train_timesteps_for_eval", 1_500_000))

    ckpt_dir = ensure_dir(out_dir / "checkpoints")
    clean_dir_cfg = exp_cfg.get("clean_policy_dir")
    flag_dir_cfg = exp_cfg.get("flag_policy_dir")

    cell_records: list[dict[str, Any]] = []
    arm_episode_success: dict[str, list[float]] = {a: [] for a in arms}
    arm_episode_vel: dict[str, list[float]] = {a: [] for a in arms}
    arm_episode_fuel: dict[str, list[float]] = {a: [] for a in arms}

    for seed in seeds:
        clean_model, clean_vn = _load_or_train_policy(
            rl_cfg,
            mode="clean",
            policy_dir_cfg=clean_dir_cfg,
            fallback_dir=ckpt_dir / "rl_clean",
            timesteps=rl_steps,
            seed=seed,
            resume=resume,
            logger=logger,
        )
        need_flag_policy = "A4" in arms
        if need_flag_policy:
            flag_model, flag_vn = _load_or_train_policy(
                rl_cfg,
                mode="flag_in_obs",
                policy_dir_cfg=flag_dir_cfg,
                fallback_dir=ckpt_dir / "rl_flag_in_obs",
                timesteps=rl_steps,
                seed=seed,
                resume=resume,
                logger=logger,
            )
        else:
            flag_model, flag_vn = clean_model, clean_vn

        # Train online telemetry detector on clean rollouts of the trained clean policy
        n_clean_ep = int(det_cfg.get("clean_rollout_episodes", 40))
        n_val_ep = max(2, n_clean_ep // 4)
        rollouts = _collect_clean_rollouts(
            clean_model, clean_vn, env_cfg, n_episodes=n_clean_ep + n_val_ep, seed=seed
        )
        detector = train_simulator_detector(
            clean_train_seqs=rollouts[:n_clean_ep],
            clean_val_seqs=rollouts[n_clean_ep:],
            detector_cfg=det_cfg,
            checkpoint_path=ckpt_dir / f"detector_seed{seed}.pt",
            seed=seed,
            logger=logger,
        )

        for ftype in fault_types:
            for sev in severities:
                for arm in arms:
                    pol_model = flag_model if arm == "A4" else clean_model
                    pol_vn = flag_vn if arm == "A4" else clean_vn
                    res = _evaluate_arm_cell(
                        arm=arm,
                        model=pol_model,
                        vec_norm=pol_vn,
                        detector=detector,
                        env_cfg=env_cfg,
                        faults_cfg=faults_cfg,
                        fallback_cfg=fb_cfg,
                        fault_type=ftype,
                        severity=sev,
                        seed=seed,
                        n_episodes=eval_episodes,
                    )
                    arm_episode_success[arm].extend(res.pop("ep_success"))
                    arm_episode_vel[arm].extend(res.pop("ep_impact_vel"))
                    arm_episode_fuel[arm].extend(res.pop("ep_fuel"))
                    cell_records.append(res)

    arm_summary: dict[str, Any] = {}
    for arm in arms:
        arm_cells = [c for c in cell_records if c["arm"] == arm]
        lat_vals = [
            c["detector"]["mean_latency"]
            for c in arm_cells
            if not np.isnan(c["detector"]["mean_latency"])
        ]
        arm_summary[arm] = {
            "success_rate": bootstrap_ci(arm_episode_success[arm], n_resamples=n_boot, seed=0),
            "impact_velocity": bootstrap_ci(arm_episode_vel[arm], n_resamples=n_boot, seed=0),
            "fuel_used": bootstrap_ci(arm_episode_fuel[arm], n_resamples=n_boot, seed=0),
            "detector_precision_mean": float(
                np.mean([c["detector"]["precision"] for c in arm_cells])
            ),
            "detector_recall_mean": float(np.mean([c["detector"]["recall"] for c in arm_cells])),
            "detector_far_mean": float(np.mean([c["detector"]["far"] for c in arm_cells])),
            "detector_latency_mean": float(np.mean(lat_vals)) if lat_vals else float("nan"),
        }

    paired_vs_a0: dict[str, Any] = {}
    if "A0" in arms:
        base_vals = arm_episode_success["A0"]
        for arm in arms:
            if arm == "A0":
                continue
            paired_vs_a0[f"{arm}_vs_A0"] = paired_bootstrap_test(
                arm_episode_success[arm], base_vals, n_resamples=n_boot, seed=0
            )

    if logger:
        for arm in arms:
            sr = arm_summary[arm]["success_rate"]
            logger.info(
                "Arm %s | success=%.3f [%.3f, %.3f] | det_recall=%.3f det_far=%.3f",
                arm,
                sr["mean"],
                sr["ci_low"],
                sr["ci_high"],
                arm_summary[arm]["detector_recall_mean"],
                arm_summary[arm]["detector_far_mean"],
            )

    output = {
        "arms": arms,
        "fault_types": fault_types,
        "severities": severities,
        "seeds": seeds,
        "eval_episodes": eval_episodes,
        "arm_summary": arm_summary,
        "paired_vs_A0": paired_vs_a0,
        "cells": cell_records,
    }
    save_json(output, out_dir / "experiment_results.json")
    return output
