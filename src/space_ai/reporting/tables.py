"""Markdown table generation and CLI `report.build` handler."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from space_ai.common.io import ensure_dir, load_json
from space_ai.common.paths import outputs_dir, resolve_path
from space_ai.reporting.plots import (
    plot_fault_aware_arms,
    plot_fault_type_breakdown,
    plot_score_trace,
    plot_telemetry_comparison,
)


def _fmt_mean_std(entry: dict[str, Any] | None) -> str:
    if not entry:
        return "n/a"
    mean = entry.get("mean")
    std = entry.get("std")
    if mean is None:
        return "n/a"
    return f"{float(mean):.3f} ± {float(std or 0.0):.3f}"


def format_telemetry_table(model_summaries: dict[str, dict[str, Any]]) -> str:
    """Format SMAP/MSL telemetry metrics as a Markdown table."""
    lines = [
        "| Model | PA-F1 | Strict F1 | Event Precision | Event Recall | Event F1 | Mean Latency (steps) |",
        "|---|---|---|---|---|---|---|",
    ]
    for model_name, agg in model_summaries.items():
        lines.append(
            f"| {model_name} | {_fmt_mean_std(agg.get('pa_f1'))} | "
            f"{_fmt_mean_std(agg.get('strict_f1'))} | "
            f"{_fmt_mean_std(agg.get('event_precision'))} | "
            f"{_fmt_mean_std(agg.get('event_recall'))} | "
            f"{_fmt_mean_std(agg.get('event_f1'))} | "
            f"{_fmt_mean_std(agg.get('mean_latency'))} |"
        )
    return "\n".join(lines)


def format_ablation_table(exp_results: dict[str, Any]) -> str:
    """Format fault-aware ablation matrix results (A0..A4) as a Markdown table."""
    arm_summary = exp_results.get("arm_summary", {})
    paired = exp_results.get("paired_vs_A0", {})
    lines = [
        "| Arm | Landing Success (95% CI) | Impact Vel (m/s) | Fuel Used | Det. Precision | Det. Recall | Det. FAR | Mean Latency | Paired Diff vs A0 (p) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, stats in arm_summary.items():
        sr = stats["success_rate"]
        iv = stats["impact_velocity"]
        fu = stats["fuel_used"]
        p_info = paired.get(f"{arm}_vs_A0")
        p_str = f"{p_info['mean_diff']:+.3f} (p={p_info['p_value']:.4f})" if p_info else "baseline"
        lines.append(
            f"| {arm} | {sr['mean']:.3f} [{sr['ci_low']:.3f}, {sr['ci_high']:.3f}] | "
            f"{iv['mean']:.2f} | {fu['mean']:.1f} | "
            f"{stats['detector_precision_mean']:.3f} | "
            f"{stats['detector_recall_mean']:.3f} | "
            f"{stats['detector_far_mean']:.3f} | "
            f"{stats['detector_latency_mean']:.1f} | {p_str} |"
        )
    return "\n".join(lines)


def _discover_results(
    search_root: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, Path | None]:
    telemetry_summaries: dict[str, dict[str, Any]] = {}
    latest_scores_npz: Path | None = None
    latest_fa: dict[str, Any] | None = None

    if not search_root.exists():
        return telemetry_summaries, latest_fa, latest_scores_npz

    for tel_file in sorted(search_root.rglob("telemetry_summary.json")):
        data = load_json(tel_file)
        name = str(data.get("model", tel_file.parent.name))
        telemetry_summaries[name] = data.get("aggregate", {})
        npz = tel_file.parent / "scores.npz"
        if npz.exists():
            latest_scores_npz = npz

    fa_files = sorted(search_root.rglob("experiment_results.json"))
    if fa_files:
        latest_fa = load_json(fa_files[-1])

    return telemetry_summaries, latest_fa, latest_scores_npz


def build_report(
    cfg: dict[str, Any],
    out_dir: Path,
    logger: Any | None = None,
) -> dict[str, Any]:
    """CLI handler for `report.build`: generate Markdown tables and PNG plots."""
    results_dir_cfg = cfg.get("results_dir")
    search_root = resolve_path(results_dir_cfg) if results_dir_cfg else outputs_dir()
    tel_summaries, fa_results, scores_npz = _discover_results(search_root)

    if fa_results is None and cfg.get("smoke", False):
        from space_ai.fault_aware.run_experiment import run_experiment

        if logger:
            logger.info(
                "No prior experiment_results.json found in smoke mode; running smoke experiment."
            )
        fa_results = run_experiment(cfg, out_dir=out_dir, logger=logger)

    figures_dir = ensure_dir(out_dir / "figures")
    generated_plots: list[str] = []

    if tel_summaries:
        p = plot_telemetry_comparison(tel_summaries, figures_dir / "telemetry_comparison.png")
        if p:
            generated_plots.append(str(p))

    if scores_npz is not None:
        import numpy as np

        keys = list(np.load(scores_npz).files)
        smoothed_keys = [k[: -len("_smoothed")] for k in keys if k.endswith("_smoothed")]
        if smoothed_keys:
            p = plot_score_trace(scores_npz, smoothed_keys[0], figures_dir / "score_trace.png")
            if p:
                generated_plots.append(str(p))

    if fa_results is not None:
        p1 = plot_fault_aware_arms(fa_results, figures_dir / "fault_aware_arms.png")
        p2 = plot_fault_type_breakdown(fa_results, figures_dir / "fault_type_breakdown.png")
        for p in (p1, p2):
            if p:
                generated_plots.append(str(p))

    sections = ["# Experiment Report\n"]
    if tel_summaries:
        sections.append("## Telemetry Anomaly Detection (SMAP/MSL)\n")
        sections.append(format_telemetry_table(tel_summaries) + "\n")
    if fa_results is not None:
        sections.append("## Fault-Aware RL Control Ablations (A0–A4)\n")
        sections.append(format_ablation_table(fa_results) + "\n")
    if not tel_summaries and fa_results is None:
        sections.append(
            "No telemetry or fault-aware experiment outputs were found under the search directory.\n"
        )

    tables_path = out_dir / "tables.md"
    tables_path.write_text("\n".join(sections), encoding="utf-8")

    return {
        "tables_path": str(tables_path),
        "n_telemetry_models": len(tel_summaries),
        "has_fault_aware_results": fa_results is not None,
        "plots": generated_plots,
    }
