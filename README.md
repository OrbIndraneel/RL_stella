# Fault-Aware Autonomous Spacecraft Control (Telemetry Anomaly Detection + RL)

Research codebase coupling two spacecraft autonomy projects:
1. **Project A (Telemetry Anomaly Detection):** Forecasting (`lstm_forecaster`) and reconstruction (`lstm_ae`, `tcn_ae`) models on NASA SMAP/MSL telemetry with nonparametric dynamic thresholding and honest reporting (both point-adjusted and strict F1, plus event-wise precision/recall/latency).
2. **Project B (RL Spacecraft Control):** Custom 2D lunar/planetary lander (`Lander2DEnv`) with noisy 7-channel sensors, online sensor fault injection (`noise_burst`, `drift`, `stuck_at`, `dropout`, `scale_bias`), and PPO policies trained via `stable-baselines3`.
3. **Join (Fault-Aware Control):** Streaming telemetry detector gating fallback estimators (`hold_last_good`, `dynamics_estimate`, `flag_in_obs`) across a 5-arm ablation matrix (`A0..A4`) with 95% bootstrap confidence intervals and paired tests.

## Local Setup

Python **3.11** is targeted. Local runs are strictly for CPU smoke tests (`< 2 min`).

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[local,dev]"
```

> **Important:** `torch` is placed in `[local]` only—never in base dependencies—so `pip install -e .` on Kaggle preserves Kaggle's preinstalled CUDA PyTorch image.

## Kaggle Bridge Setup (No Browser Tabs)

1. Install the Kaggle CLI (`pip install kaggle` or via `[dev]`).
2. Create an API token in Kaggle (**Settings -> API -> Create New Token**).
   - Copy `.env.example` to `.env` and fill in `KAGGLE_USERNAME` and `KAGGLE_KEY`, **or**
   - Place `kaggle.json` at `~/.kaggle/kaggle.json` (Windows: `C:\Users\<you>\.kaggle\kaggle.json`; Linux/macOS: `chmod 600 ~/.kaggle/kaggle.json`).
   - If your CLI version uses the single-token environment variable, check `kaggle --help` and set the variable it requests.
3. Phone-verify your Kaggle account (required for GPU quota and kernel internet access).
4. Sync your code dataset once:
   ```bash
   python tools/kaggle_run.py sync
   ```

## One-Command Runs

### Local CPU Smoke Tests
```bash
pytest -q tests
python -m space_ai.cli data.download --smoke --out outputs/smoke_data
python -m space_ai.cli telemetry.train --config configs/telemetry/lstm_ae.yaml --smoke --out outputs/smoke_tel
python -m space_ai.cli rl.train --config configs/rl/ppo_lander.yaml --smoke --out outputs/smoke_rl
python -m space_ai.cli fault_aware.run --config configs/fault_aware/gated.yaml --smoke --out outputs/smoke_fa
python -m space_ai.cli report.build --config configs/fault_aware/gated.yaml --smoke --out outputs/smoke_report
```

### Kaggle Training from Local IDE
```bash
# GPU telemetry training
python tools/kaggle_run.py run --job "telemetry.train --config configs/telemetry/lstm_ae.yaml"
python tools/kaggle_run.py run --job "telemetry.train --config configs/telemetry/telemanom.yaml"
python tools/kaggle_run.py run --job "telemetry.train --config configs/telemetry/tcn_ae.yaml"

# CPU RL training in parallel using --tag
python tools/kaggle_run.py run --cpu --tag rl --job "rl.train --config configs/rl/ppo_lander.yaml"

# Fault-aware experiment matrix
python tools/kaggle_run.py run --cpu --tag fa --job "fault_aware.run --config configs/fault_aware/gated.yaml"

# Check status or pull outputs
python tools/kaggle_run.py status --tag rl
python tools/kaggle_run.py pull --tag rl
```

Or use VS Code **Tasks: Run Task** (`.vscode/tasks.json`).

## Known Limits

- Kaggle CLI returns logs and outputs **after** a run finishes, not live. For live curves, optionally configure Weights & Biases via Kaggle Secrets or inspect TensorBoard files after `pull`.
- One kernel slug holds one active version at a time. Always pass distinct `--tag` values (e.g. `--tag rl`) when running GPU telemetry and CPU RL jobs simultaneously (Kaggle allows 2 concurrent sessions).
- Kaggle CLI output formatting occasionally changes across releases. If `status()` or `push()` parsing fails, check `kaggle --version` and update the regexes in `tools/kaggle_run.py`.
- Kaggle sessions time out around 9 hours. `rl.train` checkpoints every 100k steps and supports `--resume` with existing checkpoint directories.
