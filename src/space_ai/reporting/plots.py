"""Matplotlib figure generators for telemetry and fault-aware RL experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from space_ai.common.io import ensure_dir


def plot_telemetry_comparison(
    model_summaries: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path | None:
    """Plot PA-F1 vs Strict F1 vs Event-wise F1 across telemetry models."""
    if not model_summaries:
        return None
    ensure_dir(out_path.parent)
    models = list(model_summaries.keys())
    pa = [float(model_summaries[m].get("pa_f1", {}).get("mean", 0.0)) for m in models]
    strict = [float(model_summaries[m].get("strict_f1", {}).get("mean", 0.0)) for m in models]
    event = [float(model_summaries[m].get("event_f1", {}).get("mean", 0.0)) for m in models]

    x = np.arange(len(models))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width, pa, width, label="Point-Adjusted F1")
    ax.bar(x, strict, width, label="Strict F1")
    ax.bar(x + width, event, width, label="Event-Wise F1")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("F1 Score")
    ax.set_title("SMAP/MSL Telemetry Anomaly Detection: PA-F1 vs Strict & Event F1")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fault_aware_arms(
    exp_results: dict[str, Any],
    out_path: Path,
) -> Path | None:
    """Plot landing success rate with 95% bootstrap CIs across ablation arms A0..A4."""
    arm_summary = exp_results.get("arm_summary", {})
    if not arm_summary:
        return None
    ensure_dir(out_path.parent)

    arms = list(arm_summary.keys())
    means = [float(arm_summary[a]["success_rate"]["mean"]) for a in arms]
    lows = [
        max(0.0, means[i] - float(arm_summary[a]["success_rate"]["ci_low"]))
        for i, a in enumerate(arms)
    ]
    highs = [
        max(0.0, float(arm_summary[a]["success_rate"]["ci_high"]) - means[i])
        for i, a in enumerate(arms)
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(arms))
    ax.bar(x, means, yerr=[lows, highs], capsize=5, color="#2b6cb0", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(arms)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Landing Success Rate")
    ax.set_title("Fault-Aware Control Ablation (95% Bootstrap CI)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_fault_type_breakdown(
    exp_results: dict[str, Any],
    out_path: Path,
) -> Path | None:
    """Plot success rate per fault type across arms."""
    cells = exp_results.get("cells", [])
    if not cells:
        return None
    ensure_dir(out_path.parent)

    arms = list(exp_results.get("arms", []))
    fault_types = list(exp_results.get("fault_types", []))
    if not arms or not fault_types:
        return None

    mat = np.zeros((len(fault_types), len(arms)), dtype=np.float64)
    for i, ft in enumerate(fault_types):
        for j, arm in enumerate(arms):
            vals = [
                float(c["success_rate"]) for c in cells if c["fault_type"] == ft and c["arm"] == arm
            ]
            mat[i, j] = float(np.mean(vals)) if vals else 0.0

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(arms)))
    ax.set_xticklabels(arms)
    ax.set_yticks(np.arange(len(fault_types)))
    ax.set_yticklabels(fault_types)
    for i in range(len(fault_types)):
        for j in range(len(arms)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="black")
    ax.set_title("Landing Success Rate by Fault Type and Control Arm")
    fig.colorbar(im, ax=ax, label="Success Rate")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_score_trace(
    scores_npz: Path,
    prefix: str,
    out_path: Path,
) -> Path | None:
    """Plot smoothed anomaly score, dynamic threshold, and true anomaly spans."""
    if not scores_npz.exists():
        return None
    data = np.load(scores_npz)
    s_key = f"{prefix}_smoothed"
    t_key = f"{prefix}_threshold"
    l_key = f"{prefix}_label"
    if s_key not in data or t_key not in data or l_key not in data:
        return None

    ensure_dir(out_path.parent)
    smoothed = data[s_key]
    thresh = data[t_key]
    labels = data[l_key]

    fig, ax = plt.subplots(figsize=(10, 3.5))
    steps = np.arange(len(smoothed))
    ax.plot(steps, smoothed, label="Smoothed Error", linewidth=1.2)
    ax.plot(steps, thresh, "--", label="Dynamic Threshold", linewidth=1.1, color="crimson")
    ax.fill_between(
        steps,
        0,
        np.max(smoothed) * 1.05 if np.max(smoothed) > 0 else 1.0,
        where=labels > 0,
        color="orange",
        alpha=0.25,
        label="True Anomaly",
    )
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Anomaly Score")
    ax.set_title(f"Anomaly Score Trace ({prefix})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
