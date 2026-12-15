"""Single CLI entrypoint for all space_ai tasks."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from space_ai.common.config import apply_overrides, apply_smoke_overrides, load_config
from space_ai.common.io import ensure_dir, save_json, save_yaml
from space_ai.common.logging import setup_logger
from space_ai.common.paths import outputs_dir, resolve_path
from space_ai.common.seed import set_seed

DEFAULT_CONFIGS: dict[str, str] = {
    "data.download": "configs/telemetry/telemanom.yaml",
    "telemetry.train": "configs/telemetry/lstm_ae.yaml",
    "telemetry.evaluate": "configs/telemetry/lstm_ae.yaml",
    "rl.train": "configs/rl/ppo_lander.yaml",
    "rl.evaluate": "configs/rl/ppo_lander.yaml",
    "fault_aware.run": "configs/fault_aware/gated.yaml",
    "report.build": "configs/fault_aware/gated.yaml",
}


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m space_ai.cli",
        description="Fault-Aware Autonomous Spacecraft Control CLI",
    )
    parser.add_argument(
        "task",
        choices=sorted(DEFAULT_CONFIGS.keys()),
        help="Task to execute.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory for config.yaml, metrics.json, run.log, checkpoints/.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast local CPU smoke configuration.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing checkpoints in --out if present.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Optional key=value config overrides (e.g. train.epochs=5).",
    )
    return parser


def _dispatch(
    task: str,
    cfg: dict[str, Any],
    out_dir: Path,
    resume: bool,
    logger: Any,
) -> dict[str, Any]:
    if task == "data.download":
        from space_ai.data.download import run_download

        return run_download(cfg, out_dir=out_dir, logger=logger)
    if task == "telemetry.train":
        from space_ai.telemetry.train import run_train

        return run_train(cfg, out_dir=out_dir, resume=resume, logger=logger)
    if task == "telemetry.evaluate":
        from space_ai.telemetry.evaluate import run_evaluate

        return run_evaluate(cfg, out_dir=out_dir, logger=logger)
    if task == "rl.train":
        from space_ai.rl.train import run_train as run_rl_train

        return run_rl_train(cfg, out_dir=out_dir, resume=resume, logger=logger)
    if task == "rl.evaluate":
        from space_ai.rl.evaluate import run_evaluate as run_rl_evaluate

        return run_rl_evaluate(cfg, out_dir=out_dir, logger=logger)
    if task == "fault_aware.run":
        from space_ai.fault_aware.run_experiment import run_experiment

        return run_experiment(cfg, out_dir=out_dir, resume=resume, logger=logger)
    if task == "report.build":
        from space_ai.reporting.tables import build_report

        return build_report(cfg, out_dir=out_dir, logger=logger)
    raise ValueError(f"Unknown task: {task}")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg_path = args.config or DEFAULT_CONFIGS[args.task]
    cfg = load_config(cfg_path)
    cfg = apply_overrides(cfg, args.overrides)
    if args.smoke:
        cfg = apply_smoke_overrides(cfg, args.task)
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg.setdefault("train", {})["seeds"] = [args.seed]
        cfg.setdefault("experiment", {})["seeds"] = [args.seed]
    cfg["task"] = args.task

    if args.out:
        out_dir = Path(args.out).expanduser()
        if not out_dir.is_absolute():
            out_dir = resolve_path(out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = outputs_dir() / args.task.replace(".", "_") / stamp

    ensure_dir(out_dir)
    ensure_dir(out_dir / "checkpoints")

    logger = setup_logger(out_dir / "run.log", name="space_ai")
    seed = int(cfg.get("seed", 0))
    set_seed(seed)

    save_yaml(cfg, out_dir / "config.yaml")
    logger.info("Starting task=%s out=%s smoke=%s seed=%s", args.task, out_dir, args.smoke, seed)

    metrics = _dispatch(args.task, cfg, out_dir=out_dir, resume=args.resume, logger=logger)
    metrics.setdefault("task", args.task)
    metrics.setdefault("smoke", bool(args.smoke))
    save_json(metrics, out_dir / "metrics.json")
    logger.info("Finished task=%s; wrote metrics to %s", args.task, out_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
