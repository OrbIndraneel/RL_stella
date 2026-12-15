"""YAML configuration loading and CLI key=value override utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from space_ai.common.paths import resolve_path


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into a copy of `base`."""
    merged = deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = deepcopy(v)
    return merged


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file, resolving optional `base_config` inheritance."""
    resolved = resolve_path(config_path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {resolved} must be a YAML mapping.")
    base_ref = cfg.pop("base_config", None)
    if base_ref:
        base_cfg = load_config(base_ref)
        cfg = deep_merge(base_cfg, cfg)
    return cfg


def _parse_value(raw: str) -> Any:
    """Parse a scalar or YAML-formatted override string into Python types."""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply dotted `key=value` CLI overrides onto a config dictionary."""
    updated = deepcopy(cfg)
    if not overrides:
        return updated
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}'. Expected key=value format.")
        key_path, raw_val = item.split("=", 1)
        keys = [k.strip() for k in key_path.split(".") if k.strip()]
        if not keys:
            raise ValueError(f"Invalid override key in '{item}'.")
        cursor = updated
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = _parse_value(raw_val)
    return updated


def apply_smoke_overrides(cfg: dict[str, Any], task: str) -> dict[str, Any]:
    """Shrink compute/data parameters for fast local CPU smoke runs."""
    out = deepcopy(cfg)
    out["smoke"] = True
    if task.startswith("telemetry."):
        out.setdefault("data", {})
        out["data"]["window_size"] = min(int(out["data"].get("window_size", 32)), 32)
        out["data"]["max_train_steps"] = 600
        out["data"]["max_test_steps"] = 300
        out["allow_synthetic_fallback"] = True
        if not out.get("channels"):
            out["channels"] = ["SMK-1"]
        else:
            out["channels"] = list(out["channels"])[:1]
        out.setdefault("train", {})
        out["train"]["epochs"] = 2
        out["train"]["batch_size"] = 32
        out["train"]["seeds"] = [0]
        out["train"]["device"] = "cpu"
        out.setdefault("thresholding", {})
        out["thresholding"]["window_size"] = 120
        out["thresholding"]["smoothing_window"] = 5
    elif task.startswith("rl."):
        out.setdefault("train", {})
        out["train"]["total_timesteps"] = 1024
        out["train"]["n_envs"] = 1
        out["train"]["n_steps"] = 128
        out["train"]["batch_size"] = 64
        out["train"]["n_epochs"] = 2
        out["train"]["checkpoint_freq"] = 512
        out["train"]["seeds"] = [0]
        out.setdefault("eval", {})
        out["eval"]["n_episodes"] = 2
    elif task in {"fault_aware.run", "report.build"}:
        out.setdefault("detector", {})
        out["detector"]["window_size"] = 16
        out["detector"]["epochs"] = 2
        out["detector"]["clean_rollout_episodes"] = 3
        out["detector"]["faulty_val_episodes"] = 2
        out.setdefault("experiment", {})
        out["experiment"]["fault_types"] = ["noise_burst", "drift"]
        out["experiment"]["severities"] = ["medium"]
        out["experiment"]["seeds"] = [0]
        out["experiment"]["eval_episodes"] = 2
        out["experiment"]["bootstrap_resamples"] = 50
        out["experiment"]["rl_train_timesteps_for_eval"] = 1024
    elif task == "data.download":
        out["allow_synthetic_fallback"] = True
        out["channels"] = ["SMK-1"]
    return out
