"""Training pipeline for SMAP/MSL telemetry anomaly detection models."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from space_ai.common.io import ensure_dir, save_checkpoint, save_json
from space_ai.common.metrics import compute_anomaly_metrics
from space_ai.common.seed import set_seed
from space_ai.data.download import download_smap_msl
from space_ai.data.smap_msl import ChannelData, list_channels, load_channel
from space_ai.data.windowing import (
    ChannelScaler,
    align_window_scores,
    create_windows,
    split_train_val,
)
from space_ai.telemetry.models import build_telemetry_model
from space_ai.telemetry.thresholding import apply_threshold


def resolve_device(device_cfg: str = "auto") -> torch.device:
    """Resolve PyTorch device from config string."""
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _make_loader(
    X: np.ndarray,
    Y: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(Y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def predict_channel_errors(
    model: nn.Module,
    X: np.ndarray,
    Y: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    target_col: int | None = 0,
) -> np.ndarray:
    """Compute scalar anomaly error per window from a trained model."""
    model.eval()
    loader = _make_loader(X, Y, batch_size=batch_size, shuffle=False)
    errs: list[np.ndarray] = []
    for bx, by in loader:
        bx = bx.to(device)
        by = by.to(device)
        per_ch = model.compute_errors(bx, by)
        if target_col is not None:
            score = per_ch[:, target_col]
        else:
            score = per_ch.mean(dim=1)
        errs.append(score.cpu().numpy())
    return np.concatenate(errs, axis=0).astype(np.float64)


def train_single_channel(
    channel: ChannelData,
    cfg: dict[str, Any],
    seed: int,
    checkpoint_path: Path,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Train and evaluate one telemetry model on a single channel and seed."""
    set_seed(seed)
    data_cfg = cfg.get("data", {})
    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("train", {})
    thresh_cfg = cfg.get("thresholding", {})

    window_size = int(data_cfg.get("window_size", 100))
    horizon = int(data_cfg.get("horizon", 0))
    if str(model_cfg.get("name", "")).lower() == "lstm_forecaster" and horizon == 0:
        horizon = 1
    step_size = int(data_cfg.get("step_size", 1))
    val_fraction = float(data_cfg.get("val_fraction", 0.15))

    # Chronological split, then fit scaler STRICTLY on train_split
    raw_train, raw_val = split_train_val(channel.train, val_fraction=val_fraction)
    scaler = ChannelScaler().fit(raw_train)
    train_scaled = scaler.transform(raw_train)
    val_scaled = scaler.transform(raw_val)
    test_scaled = scaler.transform(channel.test)

    # Guard window size on very short sequences
    eff_win = min(
        window_size,
        max(4, len(train_scaled) - horizon - 2),
        max(4, len(val_scaled) - horizon - 2),
        max(4, len(test_scaled) - horizon - 2),
    )

    X_tr, Y_tr, _, _ = create_windows(train_scaled, eff_win, horizon=horizon, step_size=step_size)
    X_va, Y_va, _, _ = create_windows(val_scaled, eff_win, horizon=horizon, step_size=step_size)
    X_te, Y_te, idx_te, _ = create_windows(
        test_scaled, eff_win, horizon=horizon, step_size=1, labels=channel.test_labels
    )

    n_channels = int(model_cfg.get("n_channels") or channel.train.shape[1])
    device = resolve_device(str(train_cfg.get("device", "auto")))
    model = build_telemetry_model(model_cfg, n_channels=n_channels, window_size=eff_win).to(device)

    batch_size = int(train_cfg.get("batch_size", 64))
    epochs = int(train_cfg.get("epochs", 30))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    patience = int(train_cfg.get("early_stopping_patience", 6))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    train_loader = _make_loader(X_tr, Y_tr, batch_size=batch_size, shuffle=True)
    val_loader = _make_loader(X_va, Y_va, batch_size=batch_size, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses: list[float] = []
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        va_losses: list[float] = []
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                pred = model(bx)
                va_losses.append(float(criterion(pred, by).item()))

        tr_loss = float(np.mean(tr_losses)) if tr_losses else 0.0
        va_loss = float(np.mean(va_losses)) if va_losses else 0.0
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)

    save_checkpoint(
        {
            "model_state_dict": model.state_dict(),
            "model_cfg": model_cfg,
            "n_channels": n_channels,
            "window_size": eff_win,
            "horizon": horizon,
            "scaler": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "seed": seed,
            "channel_id": channel.channel_id,
        },
        checkpoint_path,
    )

    # Evaluate on test series (column 0 is telemetry signal for SMAP/MSL)
    target_col = 0 if channel.train.shape[1] >= 1 else None
    raw_win_err = predict_channel_errors(
        model, X_te, Y_te, device=device, batch_size=batch_size, target_col=target_col
    )
    raw_series_err = align_window_scores(raw_win_err, idx_te, len(channel.test), fill_value=0.0)

    preds_dyn, smoothed, thresholds_dyn = apply_threshold(raw_series_err, thresh_cfg)
    dyn_metrics = compute_anomaly_metrics(channel.test_labels, preds_dyn)

    pct_cfg = {**thresh_cfg, "method": "percentile"}
    preds_pct, _, _ = apply_threshold(raw_series_err, pct_cfg)
    pct_metrics = compute_anomaly_metrics(channel.test_labels, preds_pct)

    if logger:
        logger.info(
            "Channel=%s seed=%d val_loss=%.5f | dyn PA-F1=%.3f strict-F1=%.3f event-F1=%.3f",
            channel.channel_id,
            seed,
            best_val_loss,
            dyn_metrics["point_adjusted"]["f1"],
            dyn_metrics["strict"]["f1"],
            dyn_metrics["event_wise"]["f1"],
        )

    return {
        "channel_id": channel.channel_id,
        "spacecraft": channel.spacecraft,
        "seed": seed,
        "best_val_loss": best_val_loss,
        "dynamic": dyn_metrics,
        "percentile": pct_metrics,
        "raw_errors": raw_series_err,
        "smoothed_errors": smoothed,
        "thresholds": thresholds_dyn,
        "predictions": preds_dyn,
        "labels": channel.test_labels,
        "history": history,
    }


def _aggregate_seed_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute mean ± std across seeds and channels."""
    keys = [
        ("dynamic", "point_adjusted", "f1", "pa_f1"),
        ("dynamic", "strict", "f1", "strict_f1"),
        ("dynamic", "strict", "precision", "strict_precision"),
        ("dynamic", "strict", "recall", "strict_recall"),
        ("dynamic", "event_wise", "precision", "event_precision"),
        ("dynamic", "event_wise", "recall", "event_recall"),
        ("dynamic", "event_wise", "f1", "event_f1"),
        ("dynamic", "event_wise", "mean_latency", "mean_latency"),
        ("percentile", "point_adjusted", "f1", "percentile_pa_f1"),
        ("percentile", "strict", "f1", "percentile_strict_f1"),
    ]
    summary: dict[str, Any] = {}
    for top, sub, metric, out_key in keys:
        vals = [
            float(r[top][sub][metric]) for r in records if not np.isnan(float(r[top][sub][metric]))
        ]
        summary[out_key] = {
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "std": float(np.std(vals)) if vals else float("nan"),
            "n": len(vals),
        }
    return summary


def run_train(
    cfg: dict[str, Any],
    out_dir: Path,
    resume: bool = False,
    logger: Any | None = None,
) -> dict[str, Any]:
    """CLI handler for `telemetry.train` across channels and seeds."""
    allow_synth = bool(cfg.get("allow_synthetic_fallback", False))
    data_root = download_smap_msl(allow_synthetic_fallback=allow_synth, logger=logger)

    dataset_filter = str(cfg.get("dataset", "SMAP_MSL"))
    spacecraft = dataset_filter if dataset_filter.upper() in {"SMAP", "MSL"} else None
    channels_cfg = cfg.get("channels")
    channel_ids = list_channels(root_dir=data_root, spacecraft=spacecraft, channels=channels_cfg)
    channel_slice = cfg.get("channel_slice")
    if isinstance(channel_slice, (list, tuple)) and len(channel_slice) == 2:
        start_idx = int(channel_slice[0]) if channel_slice[0] is not None else 0
        end_idx = int(channel_slice[1]) if channel_slice[1] is not None else len(channel_ids)
        channel_ids = channel_ids[start_idx:end_idx]
    if not channel_ids:
        raise RuntimeError(f"No channels found under {data_root} for filter={channels_cfg}")

    data_cfg = cfg.get("data", {})
    max_train_steps = data_cfg.get("max_train_steps")
    max_test_steps = data_cfg.get("max_test_steps")
    seeds = [int(s) for s in cfg.get("train", {}).get("seeds", [0, 1, 2])]
    device = resolve_device(str(cfg.get("train", {}).get("device", "auto")))
    if logger:
        dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
        logger.info(
            "Training telemetry model=%s channels=%d seeds=%s device=%s (%s)",
            cfg.get("model", {}).get("name"),
            len(channel_ids),
            seeds,
            device,
            dev_name,
        )

    all_records: list[dict[str, Any]] = []
    scores_archive: dict[str, np.ndarray] = {}
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    for chan_id in channel_ids:
        channel = load_channel(
            chan_id,
            root_dir=data_root,
            max_train_steps=int(max_train_steps) if max_train_steps else None,
            max_test_steps=int(max_test_steps) if max_test_steps else None,
        )
        for seed in seeds:
            ckpt_path = ckpt_dir / f"{chan_id}_seed{seed}.pt"
            res = train_single_channel(
                channel, cfg, seed=seed, checkpoint_path=ckpt_path, logger=logger
            )
            scores_archive[f"{chan_id}_seed{seed}_raw"] = res.pop("raw_errors")
            scores_archive[f"{chan_id}_seed{seed}_smoothed"] = res.pop("smoothed_errors")
            scores_archive[f"{chan_id}_seed{seed}_threshold"] = res.pop("thresholds")
            scores_archive[f"{chan_id}_seed{seed}_pred"] = res.pop("predictions")
            scores_archive[f"{chan_id}_seed{seed}_label"] = res.pop("labels")
            all_records.append(res)

    np.savez_compressed(out_dir / "scores.npz", **scores_archive)

    # Per-channel summary across seeds
    per_channel: dict[str, Any] = {}
    for chan_id in channel_ids:
        chan_recs = [r for r in all_records if r["channel_id"] == chan_id]
        per_channel[chan_id] = _aggregate_seed_metrics(chan_recs)

    aggregate = _aggregate_seed_metrics(all_records)
    output = {
        "model": cfg.get("model", {}).get("name"),
        "channels": channel_ids,
        "seeds": seeds,
        "aggregate": aggregate,
        "per_channel": per_channel,
        "runs": [{k: v for k, v in r.items() if k != "history"} for r in all_records],
    }
    save_json(output, out_dir / "telemetry_summary.json")
    return output
