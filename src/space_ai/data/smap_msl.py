"""Per-channel loaders and label parsing for NASA SMAP/MSL telemetry."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from space_ai.common.paths import data_dir


@dataclass(frozen=True)
class ChannelData:
    """Container for one spacecraft telemetry channel."""

    channel_id: str
    spacecraft: str
    train: np.ndarray
    test: np.ndarray
    test_labels: np.ndarray
    anomaly_sequences: list[list[int]]


def load_labeled_anomalies(root_dir: Path | None = None) -> pd.DataFrame:
    """Load `labeled_anomalies.csv` with parsed `anomaly_sequences`."""
    root = root_dir or (data_dir() / "smap_msl")
    csv_path = root / "labeled_anomalies.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing {csv_path}. Run `python -m space_ai.cli data.download` first."
        )
    df = pd.read_csv(csv_path)
    df["parsed_sequences"] = df["anomaly_sequences"].apply(
        lambda s: ast.literal_eval(s) if isinstance(s, str) else list(s)
    )
    return df


def build_point_labels(length: int, anomaly_sequences: list[list[int]]) -> np.ndarray:
    """Convert `[start, end]` anomaly intervals into a binary vector of shape `(length,)`."""
    labels = np.zeros(length, dtype=np.int64)
    for seq in anomaly_sequences:
        if len(seq) != 2:
            continue
        start = max(0, int(seq[0]))
        end = min(length - 1, int(seq[1]))
        if start <= end:
            labels[start : end + 1] = 1
    return labels


def list_channels(
    root_dir: Path | None = None,
    spacecraft: str | None = None,
    channels: list[str] | None = None,
) -> list[str]:
    """List available channel IDs matching optional spacecraft or explicit filter."""
    root = root_dir or (data_dir() / "smap_msl")
    df = load_labeled_anomalies(root)
    if spacecraft and spacecraft.upper() in {"SMAP", "MSL"}:
        df = df[df["spacecraft"].str.upper() == spacecraft.upper()]
    available = df["chan_id"].astype(str).tolist()
    if channels is not None:
        wanted = set(channels)
        available = [c for c in available if c in wanted]
    return available


def _ensure_2d_float32(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a[:, None]
    return a


def load_channel(
    channel_id: str,
    root_dir: Path | None = None,
    max_train_steps: int | None = None,
    max_test_steps: int | None = None,
) -> ChannelData:
    """Load train/test arrays and binary test labels for a single channel."""
    root = root_dir or (data_dir() / "smap_msl")
    df = load_labeled_anomalies(root)
    row = df[df["chan_id"].astype(str) == str(channel_id)]
    if row.empty:
        raise KeyError(f"Channel '{channel_id}' not found in labeled_anomalies.csv")

    rec: dict[str, Any] = row.iloc[0].to_dict()
    train_path = root / "train" / f"{channel_id}.npy"
    test_path = root / "test" / f"{channel_id}.npy"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing numpy files for channel '{channel_id}' under {root}")

    train = _ensure_2d_float32(np.load(train_path))
    test = _ensure_2d_float32(np.load(test_path))

    if max_train_steps is not None and train.shape[0] > max_train_steps:
        train = train[:max_train_steps]
    if max_test_steps is not None and test.shape[0] > max_test_steps:
        test = test[:max_test_steps]

    sequences: list[list[int]] = rec["parsed_sequences"]
    test_labels = build_point_labels(test.shape[0], sequences)
    return ChannelData(
        channel_id=str(channel_id),
        spacecraft=str(rec.get("spacecraft", "UNKNOWN")),
        train=train,
        test=test,
        test_labels=test_labels,
        anomaly_sequences=sequences,
    )
