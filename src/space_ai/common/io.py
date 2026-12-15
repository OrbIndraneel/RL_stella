"""File I/O helpers for JSON, YAML, and model checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if needed and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Any, path: str | Path) -> Path:
    """Write data as formatted JSON."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    return p


def load_json(path: str | Path) -> Any:
    """Read JSON from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_yaml(data: Any, path: str | Path) -> Path:
    """Write data as YAML."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return p


def save_checkpoint(payload: dict[str, Any], path: str | Path) -> Path:
    """Save a PyTorch checkpoint safely."""
    import torch

    p = Path(path)
    ensure_dir(p.parent)
    torch.save(payload, p)
    return p


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict[str, Any]:
    """Load a PyTorch checkpoint safely."""
    import torch

    return torch.load(Path(path), map_location=map_location, weights_only=False)
