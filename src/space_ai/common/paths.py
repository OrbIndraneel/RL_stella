"""Path resolution helpers reading SPACE_AI_DATA_DIR without hardcoded paths."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parents[3]


def data_dir() -> Path:
    """Return the root data directory from SPACE_AI_DATA_DIR or `<repo>/data`."""
    env_dir = os.environ.get("SPACE_AI_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return project_root() / "data"


def outputs_dir() -> Path:
    """Return the default outputs directory (`<repo>/outputs`)."""
    env_dir = os.environ.get("SPACE_AI_OUTPUTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return project_root() / "outputs"


def resolve_path(path: str | Path) -> Path:
    """Resolve a relative path against the project root or return an absolute path."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (project_root() / p).resolve()
