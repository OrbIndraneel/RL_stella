# Experiments & Honest Evaluation Notes

## Research Question

*Does a learned telemetry anomaly detector, used online as a gate with a fallback estimator, improve RL landing success under sensor faults compared with no detector?*

## Experimental Protocol

### Project A: Telemetry Anomaly Detection (NASA SMAP/MSL)
- Models:
  - `lstm_forecaster` (Telemanom-style 2-layer LSTM, 80 units, window 250, next-step forecasting)
  - `lstm_ae` (2-layer LSTM sequence autoencoder)
  - `tcn_ae` (dilated causal TCN autoencoder)
- Thresholding: Nonparametric dynamic thresholding with Telemanom false-positive pruning, compared against a fixed 99th-percentile baseline.
- Metrics reported per model (3 seeds, mean ± std):
  - Point-Adjusted F1 (included only for literature comparability)
  - **Strict Point-wise F1** (no segment-level inflation)
  - **Event-wise Precision, Recall, F1**, and **Detection Latency** (steps from true anomaly onset to first positive flag)

### Project B: RL Spacecraft Control (`Lander2DEnv`)
- Continuous 2D lander with 7 noisy sensor channels (`x, y, vx, vy, theta, omega, fuel`), `dt = 0.02`, 1000-step horizon.
- PPO (`MlpPolicy`, 2x64, `SubprocVecEnv(4)`, `VecNormalize`, 1.5M steps, checkpoints every 100k steps, 5 seeds `[0..4]`).
- Fault types: `noise_burst`, `drift`, `stuck_at`, `dropout`, `scale_bias` across `low`, `medium`, `high` severities.

### Join: Fault-Aware Control Matrix (`A0..A4`)
- `A0`: No detector, no fallback
- `A1`: Oracle ground-truth detector + `hold_last_good`
- `A2`: Learned detector + `hold_last_good`
- `A3`: Learned detector + `dynamics_estimate` (kinematic Kalman-like predictor)
- `A4`: Learned detector + `flag_in_obs` (policy trained with 7-bit fault flags appended)

## Smoke Verification vs Full Kaggle Runs

Local CPU smoke tests (`pytest -q` and `python -m space_ai.cli <task> --smoke`) validate end-to-end correctness, determinism, no train/test leakage, and streaming/batch equivalence on shrunk configurations. Full multi-seed NASA SMAP/MSL and 1.5M-step PPO runs are executed on Kaggle via `tools/kaggle_run.py` and aggregated with `python -m space_ai.cli report.build`.

## Completed Kaggle Results

### Telemetry Anomaly Detection (82 SMAP/MSL channels × 3 seeds = 246 runs/model)

| Model | Dynamic PA-F1 | Dynamic Strict F1 | Event Precision / Recall / F1 | Mean Latency (steps) |
|---|---|---|---|---|
| `lstm_forecaster` | `0.403 ± 0.468` | `0.104 ± 0.190` | `0.439 / 0.378 / 0.394` | `173.8 ± 435.6` (`n=109`) |
| `lstm_ae` | `0.229 ± 0.409` | `0.077 ± 0.187` | `0.248 / 0.222 / 0.229` | `93.9 ± 243.8` (`n=61`) |
| `tcn_ae` | `0.421 ± 0.477` | `0.085 ± 0.180` | `0.416 / 0.400 / 0.397` | `237.3 ± 535.4` (`n=110`) |

### RL Control (`ppo_lander`, 1.5M steps × 5 seeds × 100 episodes)
- Clean landing success: `27.4% ± 20.3%` (seed 2: `62.0%`), impact velocity `1.23 ± 0.82` m/s
- Faulted landing success (no gate): `19.2% ± 15.3%` (seed 2: `47.0%`), impact velocity `2.43 ± 1.09` m/s

### Fault-Aware Control Ablations (`A0–A4`, 37,500 episodes total)

| Arm | Landing Success (95% CI) | Impact Vel (m/s) | Det. Precision | Det. Recall | Det. FAR | Mean Latency | Paired Diff vs A0 (p) |
|---|---|---|---|---|---|---|---|
| A0 | `0.153 [0.145, 0.161]` | `2.77` | `0.000` | `0.000` | `0.000` | `n/a` | baseline |
| A1 | `0.178 [0.169, 0.186]` | `1.48` | `1.000` | `1.000` | `0.000` | `0.0` | `+0.025 (p=0.0000)` |
| A2 | `0.122 [0.115, 0.130]` | `5.38` | `0.397` | `0.625` | `0.302` | `17.5` | `-0.031 (p=0.0000)` |
| A3 | `0.178 [0.170, 0.187]` | `2.08` | `0.428` | `0.622` | `0.210` | `17.5` | `+0.026 (p=0.0000)` |
| A4 | `0.002 [0.001, 0.003]` | `9.02` | `0.370` | `0.877` | `0.698` | `6.4` | `-0.151 (p=0.0000)` |

## Honest Limitations

1. **SMAP/MSL Benchmark Caveats:** Published SMAP/MSL evaluations frequently rely on point-adjusted F1, which can make random or late single-point triggers appear artificially high. Always inspect strict F1 and event-wise precision/recall/latency alongside PA-F1.
2. **2D Idealized Dynamics:** `Lander2DEnv` uses rigid-body 2D Euler integration with known thrust/gravity constants. Real spacecraft dynamics exhibit fuel slosh, aerodynamic/plume effects, and actuator delays not modeled here.
3. **Open-Loop Drift Under Prolonged Faults:** `dynamics_estimate` relies on dead-reckoning during flagged channels; prolonged multi-channel faults accumulate integration drift over long durations.
4. **Kaggle Asynchronous Execution:** `tools/kaggle_run.py` pulls logs and artifacts after kernel completion rather than streaming live metrics.
