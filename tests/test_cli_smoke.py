"""End-to-end CLI smoke tests for every space_ai.cli task."""

from __future__ import annotations

from pathlib import Path

import pytest

from space_ai.cli import main


@pytest.mark.parametrize(
    "task,config",
    [
        ("data.download", "configs/telemetry/telemanom.yaml"),
        ("telemetry.train", "configs/telemetry/lstm_ae.yaml"),
        ("telemetry.evaluate", "configs/telemetry/lstm_ae.yaml"),
        ("rl.train", "configs/rl/ppo_lander.yaml"),
        ("rl.evaluate", "configs/rl/ppo_lander.yaml"),
        ("fault_aware.run", "configs/fault_aware/gated.yaml"),
        ("report.build", "configs/fault_aware/gated.yaml"),
    ],
)
def test_cli_smoke_all_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    task: str,
    config: str,
) -> None:
    monkeypatch.setenv("SPACE_AI_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SPACE_AI_OUTPUTS_DIR", str(tmp_path / "outputs"))
    out_dir = tmp_path / "run_out" / task.replace(".", "_")

    rc = main([task, "--config", config, "--out", str(out_dir), "--smoke", "--seed", "0"])
    assert rc == 0
    assert (out_dir / "config.yaml").exists()
    assert (out_dir / "metrics.json").exists()
    assert (out_dir / "run.log").exists()
    assert (out_dir / "checkpoints").is_dir()
