"""Evaluation pipeline for saved telemetry anomaly detection checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from space_ai.common.io import load_checkpoint, save_json
from space_ai.common.metrics import compute_anomaly_metrics
from space_ai.common.paths import resolve_path
from space_ai.data.download import download_smap_msl
from space_ai.data.smap_msl import list_channels, load_channel
from space_ai.data.windowing import ChannelScaler, align_window_scores, create_windows
from space_ai.telemetry.models import build_telemetry_model
from space_ai.telemetry.thresholding import apply_threshold
from space_ai.telemetry.train import (
    _aggregate_seed_metrics,
    predict_channel_errors,
    resolve_device,
    run_train,
)


def run_evaluate(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Evaluate telemetry checkpoints from `checkpoint_dir` (or train first in smoke mode)."""
    ckpt_dir_cfg = cfg.get("checkpoint_dir")
    ckpt_dir = resolve_path(ckpt_dir_cfg) if ckpt_dir_cfg else (out_dir / "checkpoints")
    ckpt_files = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []

    if not ckpt_files:
        if cfg.get("smoke", False):
            if logger:
                logger.info("No checkpoints found in smoke mode; training smoke checkpoint first.")
            return run_train(cfg, out_dir=out_dir, logger=logger)
        raise FileNotFoundError(
            f"No telemetry checkpoints (*.pt) found in {ckpt_dir}. Pass checkpoint_dir=<dir>."
        )

    allow_synth = bool(cfg.get("allow_synthetic_fallback", False))
    data_root = download_smap_msl(allow_synthetic_fallback=allow_synth, logger=logger)
    data_cfg = cfg.get("data", {})
    max_test_steps = data_cfg.get("max_test_steps")
    thresh_cfg = cfg.get("thresholding", {})
    device = resolve_device(str(cfg.get("train", {}).get("device", "auto")))
    available = set(list_channels(root_dir=data_root))

    records: list[dict[str, Any]] = []
    scores_archive: dict[str, np.ndarray] = {}

    for ckpt_path in ckpt_files:
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        chan_id = str(ckpt["channel_id"])
        if chan_id not in available:
            continue
        seed = int(ckpt.get("seed", 0))
        channel = load_channel(
            chan_id,
            root_dir=data_root,
            max_test_steps=int(max_test_steps) if max_test_steps else None,
        )
        scaler = ChannelScaler.from_state_dict(ckpt["scaler"])
        test_scaled = scaler.transform(channel.test)
        win = int(ckpt["window_size"])
        horizon = int(ckpt["horizon"])
        X_te, Y_te, idx_te, _ = create_windows(
            test_scaled, win, horizon=horizon, step_size=1, labels=channel.test_labels
        )

        model = build_telemetry_model(
            ckpt["model_cfg"],
            n_channels=int(ckpt["n_channels"]),
            window_size=win,
        ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])

        target_col = 0 if channel.test.shape[1] >= 1 else None
        raw_win_err = predict_channel_errors(
            model, X_te, Y_te, device=device, target_col=target_col
        )
        raw_series_err = align_window_scores(raw_win_err, idx_te, len(channel.test), fill_value=0.0)

        preds_dyn, smoothed, thresholds_dyn = apply_threshold(raw_series_err, thresh_cfg)
        dyn_metrics = compute_anomaly_metrics(channel.test_labels, preds_dyn)
        preds_pct, _, _ = apply_threshold(raw_series_err, {**thresh_cfg, "method": "percentile"})
        pct_metrics = compute_anomaly_metrics(channel.test_labels, preds_pct)

        scores_archive[f"{chan_id}_seed{seed}_raw"] = raw_series_err
        scores_archive[f"{chan_id}_seed{seed}_smoothed"] = smoothed
        scores_archive[f"{chan_id}_seed{seed}_threshold"] = thresholds_dyn
        scores_archive[f"{chan_id}_seed{seed}_pred"] = preds_dyn
        scores_archive[f"{chan_id}_seed{seed}_label"] = channel.test_labels

        records.append(
            {
                "channel_id": chan_id,
                "spacecraft": channel.spacecraft,
                "seed": seed,
                "dynamic": dyn_metrics,
                "percentile": pct_metrics,
            }
        )

    np.savez_compressed(out_dir / "scores.npz", **scores_archive)
    summary = {
        "aggregate": _aggregate_seed_metrics(records),
        "runs": records,
    }
    save_json(summary, out_dir / "telemetry_eval.json")
    return summary
