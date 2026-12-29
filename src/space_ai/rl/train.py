"""PPO training pipeline for Lander2DEnv (clean, fault-robust, and flag_in_obs policies)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

from space_ai.common.config import load_config
from space_ai.common.io import ensure_dir, save_json
from space_ai.common.seed import set_seed
from space_ai.rl.envs.lander2d import Lander2DEnv
from space_ai.rl.envs.sensors import N_SENSOR_CHANNELS
from space_ai.rl.faults import FaultInjectorWrapper


class FlagObservationWrapper(gym.Wrapper):
    """Appends 7-channel fault flag bits to the observation for `flag_in_obs` training."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        base_box = env.observation_space
        assert isinstance(base_box, spaces.Box)
        low = np.concatenate([base_box.low, np.zeros(N_SENSOR_CHANNELS, dtype=np.float32)])
        high = np.concatenate([base_box.high, np.ones(N_SENSOR_CHANNELS, dtype=np.float32)])
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

    def _augment(self, obs: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        flags = np.asarray(
            info.get("fault_mask", np.zeros(N_SENSOR_CHANNELS, dtype=np.float32)),
            dtype=np.float32,
        )
        return np.concatenate([obs.astype(np.float32), flags], axis=0)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        return self._augment(obs, info), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._augment(obs, info), reward, terminated, truncated, info


def make_env_fn(
    env_cfg: dict[str, Any],
    faults_cfg: dict[str, Any],
    mode: str,
    faults_enabled: bool,
    episode_prob: float,
    seed: int,
    rank: int,
) -> Callable[[], gym.Env]:
    """Create an environment factory function for VecEnv."""

    def _init() -> gym.Env:
        base: gym.Env = Lander2DEnv(env_cfg)
        use_faults = faults_enabled or mode in {"robust", "flag_in_obs"}
        env: gym.Env = FaultInjectorWrapper(
            base,
            faults_cfg=faults_cfg,
            enabled=use_faults,
            episode_prob=episode_prob,
        )
        if mode == "flag_in_obs":
            env = FlagObservationWrapper(env)
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    return _init


def build_vec_env(
    cfg: dict[str, Any],
    seed: int,
    n_envs: int,
    use_vec_normalize: bool = True,
    training: bool = True,
) -> VecEnv:
    """Construct SubprocVecEnv (or DummyVecEnv when n_envs == 1) with optional VecNormalize."""
    env_cfg = cfg.get("env", {})
    faults_section = cfg.get("faults", {})
    faults_path = faults_section.get("config_path", "configs/rl/faults.yaml")
    faults_cfg = load_config(faults_path) if faults_path else {}
    mode = str(cfg.get("mode", "clean"))
    faults_enabled = bool(faults_section.get("enabled", False))
    episode_prob = float(faults_section.get("episode_prob", 0.7))

    fns = [
        make_env_fn(
            env_cfg=env_cfg,
            faults_cfg=faults_cfg,
            mode=mode,
            faults_enabled=faults_enabled,
            episode_prob=episode_prob,
            seed=seed,
            rank=i,
        )
        for i in range(n_envs)
    ]
    vec_env: VecEnv = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    if use_vec_normalize:
        norm_reward = (
            bool(cfg.get("train", {}).get("vec_normalize_reward", False)) if training else False
        )
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=norm_reward, clip_obs=10.0)
    return vec_env


def _find_latest_checkpoint(seed_dir: Path) -> tuple[Path | None, int]:
    if not seed_dir.exists():
        return None, 0
    best_steps = -1
    best_path: Path | None = None
    for p in seed_dir.glob("ppo_lander_*_steps.zip"):
        m = re.search(r"ppo_lander_(\d+)_steps\.zip", p.name)
        if m:
            steps = int(m.group(1))
            if steps > best_steps:
                best_steps = steps
                best_path = p
    return best_path, max(0, best_steps)


def evaluate_policy_on_env(
    model: PPO,
    cfg: dict[str, Any],
    vec_norm_path: Path | None,
    n_episodes: int = 20,
    seed: int = 0,
    faults_enabled: bool = False,
    deterministic: bool = True,
) -> dict[str, float]:
    """Evaluate a trained PPO policy on clean or faulty episodes."""
    eval_cfg = dict(cfg)
    eval_cfg.setdefault("faults", {})
    eval_cfg["faults"] = {**eval_cfg["faults"], "enabled": faults_enabled}
    raw_env = build_vec_env(
        eval_cfg, seed=seed + 500, n_envs=1, use_vec_normalize=False, training=False
    )

    vec_norm: VecNormalize | None = None
    if vec_norm_path is not None and vec_norm_path.exists():
        vec_norm = VecNormalize.load(str(vec_norm_path), raw_env)
        vec_norm.training = False
        vec_norm.norm_reward = False
        env: VecEnv = vec_norm
    else:
        env = raw_env

    landings = 0
    crashes = 0
    impact_vels: list[float] = []
    fuels: list[float] = []
    rewards: list[float] = []

    for ep in range(n_episodes):
        env.seed(seed * 1000 + ep)
        obs = env.reset()
        done = False
        ep_reward = 0.0
        last_info: dict[str, Any] = {}
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, dones, infos = env.step(action)
            ep_reward += float(reward[0])
            done = bool(dones[0])
            last_info = infos[0]

        if last_info.get("landed", False):
            landings += 1
        if last_info.get("crashed", False) or last_info.get("out_of_bounds", False):
            crashes += 1
        impact_vels.append(float(last_info.get("impact_velocity", 0.0)))
        fuels.append(float(last_info.get("fuel_used", 0.0)))
        rewards.append(ep_reward)

    env.close()
    return {
        "n_episodes": n_episodes,
        "success_rate": landings / max(1, n_episodes),
        "crash_rate": crashes / max(1, n_episodes),
        "mean_impact_velocity": float(np.mean(impact_vels)),
        "mean_fuel_used": float(np.mean(fuels)),
        "mean_reward": float(np.mean(rewards)),
    }


def train_ppo_seed(
    cfg: dict[str, Any],
    seed: int,
    seed_dir: Path,
    resume: bool = False,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Train one PPO seed with periodic checkpoints and optional resume."""
    set_seed(seed)
    ensure_dir(seed_dir)
    train_cfg = cfg.get("train", {})
    eval_cfg = cfg.get("eval", {})

    total_timesteps = int(train_cfg.get("total_timesteps", 1_500_000))
    n_envs = int(train_cfg.get("n_envs", 4))
    checkpoint_freq = int(train_cfg.get("checkpoint_freq", 100_000))
    use_vn = bool(train_cfg.get("vec_normalize", True))

    vec_env = build_vec_env(cfg, seed=seed, n_envs=n_envs, use_vec_normalize=use_vn, training=True)

    ckpt_path, done_steps = _find_latest_checkpoint(seed_dir) if resume else (None, 0)
    if resume and ckpt_path is not None:
        vn_ckpt = seed_dir / f"ppo_lander_vecnormalize_{done_steps}_steps.pkl"
        if use_vn and vn_ckpt.exists():
            vec_env.close()
            base_env = build_vec_env(
                cfg, seed=seed, n_envs=n_envs, use_vec_normalize=False, training=True
            )
            vec_env = VecNormalize.load(str(vn_ckpt), base_env)
        model = PPO.load(str(ckpt_path), env=vec_env, device="cpu")
        remaining = max(0, total_timesteps - done_steps)
        if logger:
            logger.info(
                "Resuming seed=%d from %s (%d/%d steps)",
                seed,
                ckpt_path.name,
                done_steps,
                total_timesteps,
            )
    else:
        policy_kwargs = {"net_arch": [int(x) for x in train_cfg.get("net_arch", [64, 64])]}
        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(train_cfg.get("learning_rate", 3e-4)),
            n_steps=int(train_cfg.get("n_steps", 2048)),
            batch_size=int(train_cfg.get("batch_size", 64)),
            n_epochs=int(train_cfg.get("n_epochs", 10)),
            gamma=float(train_cfg.get("gamma", 0.99)),
            gae_lambda=float(train_cfg.get("gae_lambda", 0.95)),
            clip_range=float(train_cfg.get("clip_range", 0.2)),
            ent_coef=float(train_cfg.get("ent_coef", 0.005)),
            policy_kwargs=policy_kwargs,
            seed=seed,
            device="cpu",
            verbose=0,
        )
        remaining = total_timesteps

    if remaining > 0:
        save_freq = max(1, checkpoint_freq // max(1, n_envs))
        callback = CheckpointCallback(
            save_freq=save_freq,
            save_path=str(seed_dir),
            name_prefix="ppo_lander",
            save_vecnormalize=use_vn,
        )
        model.learn(
            total_timesteps=remaining,
            callback=callback,
            reset_num_timesteps=not (resume and ckpt_path is not None),
        )

    final_model_path = seed_dir / "final_model.zip"
    model.save(str(final_model_path))
    vn_final_path: Path | None = None
    if isinstance(vec_env, VecNormalize):
        vn_final_path = seed_dir / "vec_normalize.pkl"
        vec_env.save(str(vn_final_path))
    vec_env.close()

    n_eval = int(eval_cfg.get("n_episodes", 100))
    det = bool(eval_cfg.get("deterministic", True))
    clean_eval = evaluate_policy_on_env(
        model,
        cfg,
        vn_final_path,
        n_episodes=n_eval,
        seed=seed,
        faults_enabled=False,
        deterministic=det,
    )
    fault_eval = evaluate_policy_on_env(
        model,
        cfg,
        vn_final_path,
        n_episodes=n_eval,
        seed=seed,
        faults_enabled=True,
        deterministic=det,
    )

    if logger:
        logger.info(
            "RL seed=%d | clean_success=%.3f fault_success=%.3f",
            seed,
            clean_eval["success_rate"],
            fault_eval["success_rate"],
        )

    return {
        "seed": seed,
        "model_path": str(final_model_path),
        "vec_normalize_path": str(vn_final_path) if vn_final_path else None,
        "clean_eval": clean_eval,
        "fault_eval": fault_eval,
    }


def run_train(
    cfg: dict[str, Any],
    out_dir: Path,
    resume: bool = False,
    logger: Any | None = None,
) -> dict[str, Any]:
    """CLI handler for `rl.train` across configured seeds."""
    seeds = [int(s) for s in cfg.get("train", {}).get("seeds", [0, 1, 2, 3, 4])]
    ckpt_root = ensure_dir(out_dir / "checkpoints")

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        res = train_ppo_seed(
            cfg,
            seed=seed,
            seed_dir=ckpt_root / f"seed_{seed}",
            resume=resume,
            logger=logger,
        )
        runs.append(res)

    def _agg(section: str, key: str) -> dict[str, float]:
        vals = [float(r[section][key]) for r in runs]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    summary = {
        "mode": cfg.get("mode", "clean"),
        "seeds": seeds,
        "aggregate": {
            "clean_success_rate": _agg("clean_eval", "success_rate"),
            "clean_impact_velocity": _agg("clean_eval", "mean_impact_velocity"),
            "clean_fuel_used": _agg("clean_eval", "mean_fuel_used"),
            "fault_success_rate": _agg("fault_eval", "success_rate"),
            "fault_impact_velocity": _agg("fault_eval", "mean_impact_velocity"),
            "fault_fuel_used": _agg("fault_eval", "mean_fuel_used"),
        },
        "runs": runs,
    }
    save_json(summary, out_dir / "rl_summary.json")
    return summary
