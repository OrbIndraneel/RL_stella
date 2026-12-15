# Architectural & Design Decisions

This document logs concrete choices made where requirements left implementation details open.

## 1. Repository Root Layout
- **Decision:** Use the workspace root (`RL_stella/`) directly as the `space-ai` repository root (`pyproject.toml`, `.vscode/`, `src/space_ai/`, `configs/`, `tests/`, `tools/`).
- **Rationale:** Keeps VS Code tasks, `pytest`, `Makefile`, and `tools/kaggle_run.py` relative paths immediately functional without an extra nested directory.

## 2. NASA SMAP/MSL Data Acquisition & Checksum Verification
- **Decision:** Download the official NASA Telemanom archive from `https://s3-us-west-2.amazonaws.com/telemanom/data.zip` (containing `train/`, `test/`, and `labeled_anomalies.csv` from `khundman/telemanom` if bundled, or fetch `labeled_anomalies.csv` directly from `https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv`), compute and persist a SHA-256 manifest in `SPACE_AI_DATA_DIR/smap_msl/manifest.json` on download, and verify file integrity against the manifest (and optional known hash) on subsequent loads.
- **Rationale:** The S3 `data.zip` contains `train/*.npy` and `test/*.npy`, while `labeled_anomalies.csv` lives in the `telemanom` GitHub repo. Caching + SHA-256 verification avoids repeated downloads and detects partial/corrupt files.
- **Smoke / Offline Fallback:** For `--smoke` or offline unit tests when `SPACE_AI_DATA_DIR` has no downloaded NASA archive, `smap_msl.py` supports deterministic synthetic SMAP-like multi-channel telemetry generation when `allow_synthetic_fallback: true` (used in `--smoke` only, never silently in full runs).

## 3. Multi-Channel Telemetry & Per-Channel Sensor Flagging
- **Decision:** All three telemetry models (`lstm_forecaster`, `lstm_ae`, `tcn_ae`) accept `n_channels` as a constructor parameter.
  - On SMAP/MSL, `n_channels` is inferred from each channel's `.npy` feature matrix (typically 25 features: 1 telemetry channel at column 0 + 24 encoded command features), while anomaly scoring and dynamic thresholding target column 0 (`target_channel: 0`) to match the Telemanom evaluation protocol.
  - On the 2D lander simulator (`n_channels = 7`), all 7 sensor channels are continuous telemetry signals; the models reconstruct/predict all 7 channels and `DetectorWrapper` computes both an aggregate anomaly score (for gating) and per-channel normalized residuals (for channel-level fallback masking).
- **Rationale:** Satisfies both NASA SMAP/MSL comparability and fine-grained per-sensor fallback in Project B without duplicating model architectures.

## 4. 2D Lander Physics & Reward Shaping
- **Decision:** Lunar-scale gravity (`g = 1.62 m/s^2`), explicit Euler step `dt = 0.02s`, initial altitude `40 m`, `max_steps = 1000` (20 s flight), main thrust acceleration up to `6.0 m/s^2` (`~3.7x` hover thrust), attitude torque acceleration `2.5 rad/s^2`.
- **Observations:** 7 noisy sensor channels `[x, y, vx, vy, theta, omega, fuel]`. In `flag_in_obs` mode (Arm A4), the observation vector is concatenated with 7 binary flag bits `[0/1]^7` (total 14 dims) so the policy knows which channels are currently flagged.
- **Reward:** Dense potential-based shaping toward `(0, 0)` pad with low speed and upright attitude, small fuel penalty, `+100` soft landing bonus (`|x| <= pad_half_width`, `|vy| <= v_max`, `|vx| <= v_max`, `|theta| <= theta_max`), `-100` crash or out-of-bounds penalty.

## 5. Online Detector Action Conditioning & Fallbacks
- **Decision:** `DetectorWrapper` stores a sliding window of `(sensors, last_action)` or sensor readings (default: 7 sensor channels; action is passed to `DynamicsEstimator` fallback).
- **Dynamics Estimator (`dynamics_estimate`):** Extended / linearised alpha-beta & kinematic state predictor using the known 2D lander Euler equations (`x, y, vx, vy, theta, omega, fuel`) and last applied action `[main_thrust, torque]`. Unflagged channels fuse the sensor measurement via Kalman-like gain; flagged channels rely strictly on the dynamics prediction with uncertainty growth capped cleanly.

## 6. Event-Wise Evaluation & Latency
- **Decision:** Predicted positive intervals overlapping a ground-truth anomaly interval by >= 1 step count as a true positive event (1-to-1 matched per true event for recall/latency, while non-overlapping predicted intervals count as false positive events for precision). Latency is `(first_flag_step - true_onset_step)` over detected true events.

## 7. Kaggle Runner & Torch Exclusion
- **Decision:** `pyproject.toml` keeps `torch` strictly in `[project.optional-dependencies].local` so `pip install -e .` on Kaggle never overwrites Kaggle's CUDA PyTorch build. In `tools/kaggle_run.py`, the remote `RUNNER` installs `space_ai` with `--no-build-isolation --no-deps` (installing `gymnasium`/`stable-baselines3` only for RL/fault-aware jobs) and attaches `patrickfleith/nasa-anomaly-detection-dataset-smap-msl` in `dataset_sources` so GPU telemetry runs succeed even if PyPI/S3 outbound access is restricted inside Kaggle kernels.
