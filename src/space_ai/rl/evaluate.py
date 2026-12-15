"""Evaluation entrypoint for trained PPO lander policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from space_ai.common.io import save_json
from space_ai.common.paths import resolve_path
from space_ai.rl.train import evaluate_policy_on_env, run_train


def run_evaluate(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Evaluate saved PPO checkpoints (or train smoke checkpoints when `--smoke` has none)."""
    ckpt_cfg = cfg.get("checkpoint_dir")
    ckpt_root = resolve_path(ckpt_cfg) if ckpt_cfg else (out_dir / "checkpoints")
    model_files = sorted(ckpt_root.rglob("final_model.zip")) if ckpt_root.exists() else []

    if not model_files:
        if cfg.get("smoke", False):
            if logger:
                logger.info("No RL checkpoints found in smoke mode; training smoke policy first.")
            return run_train(cfg, out_dir=out_dir, logger=logger)
        raise FileNotFoundError(
            f"No final_model.zip checkpoints found under {ckpt_root}. Pass checkpoint_dir=<dir>."
        )

    eval_cfg = cfg.get("eval", {})
    n_eval = int(eval_cfg.get("n_episodes", 100))
    det = bool(eval_cfg.get("deterministic", True))

    runs: list[dict[str, Any]] = []
    for idx, model_path in enumerate(model_files):
        seed_dir = model_path.parent
        vn_path = seed_dir / "vec_normalize.pkl"
        model = PPO.load(str(model_path), device="cpu")
        clean_eval = evaluate_policy_on_env(
            model,
            cfg,
            vn_path if vn_path.exists() else None,
            n_episodes=n_eval,
            seed=idx,
            faults_enabled=False,
            deterministic=det,
        )
        fault_eval = evaluate_policy_on_env(
            model,
            cfg,
            vn_path if vn_path.exists() else None,
            n_episodes=n_eval,
            seed=idx,
            faults_enabled=True,
            deterministic=det,
        )
        runs.append(
            {
                "checkpoint": str(model_path),
                "clean_eval": clean_eval,
                "fault_eval": fault_eval,
            }
        )

    summary = {
        "n_models": len(runs),
        "clean_success_rate_mean": float(np.mean([r["clean_eval"]["success_rate"] for r in runs])),
        "fault_success_rate_mean": float(np.mean([r["fault_eval"]["success_rate"] for r in runs])),
        "runs": runs,
    }
    save_json(summary, out_dir / "rl_eval.json")
    return summary
