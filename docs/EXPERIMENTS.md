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

## Honest Limitations

1. **SMAP/MSL Benchmark Caveats:** Published SMAP/MSL evaluations frequently rely on point-adjusted F1, which can make random or late single-point triggers appear artificially high. Always inspect strict F1 and event-wise precision/recall/latency alongside PA-F1.
2. **2D Idealized Dynamics:** `Lander2DEnv` uses rigid-body 2D Euler integration with known thrust/gravity constants. Real spacecraft dynamics exhibit fuel slosh, aerodynamic/plume effects, and actuator delays not modeled here.
3. **Open-Loop Drift Under Prolonged Faults:** `dynamics_estimate` relies on dead-reckoning during flagged channels; prolonged multi-channel faults accumulate integration drift over long durations.
4. **Kaggle Asynchronous Execution:** `tools/kaggle_run.py` pulls logs and artifacts after kernel completion rather than streaming live metrics.
