# MASTER PROMPT: Fault-Aware Autonomous Spacecraft Control (Telemetry Anomaly Detection + RL)

## 0. ROLE

Senior ML engineer and research-software architect. Build the full repository with complete, runnable, tested code.

## 1. OBJECTIVE

One research codebase with two coupled projects:
- **Project A, Telemetry Anomaly Detection (low compute):** Detect anomalies in NASA SMAP/MSL spacecraft telemetry using forecasting and reconstruction models.
- **Project B, RL Spacecraft Control (medium compute):** Train an RL agent to land or stabilise a spacecraft in a custom 2D simulator.
- **Join, Fault-Aware Control:** Inject sensor faults into Project B. Use the Project A detector to flag faults online. Trigger a fallback. Show that the detector improves landing safety.

Research question: *Does a learned telemetry anomaly detector, used online as a gate with a fallback estimator, improve RL landing success under sensor faults compared with no detector?*

## 2. HARD CONSTRAINTS

1. Local machine = CPU only, small smoke tests only (< 2 min, < 2 GB RAM).
2. All real training runs on Kaggle (GPU for telemetry deep models, CPU for RL).
3. Everything launched from local IDE via `tools/kaggle_run.py`.
4. Python 3.11. Fully seeded and reproducible. Config-driven (YAML). No hardcoded paths.
5. Do not put `torch` in `pyproject.toml` base dependencies (put in `[local]` extra only).
6. Report both point-adjusted F1 and strict (non point-adjusted) F1 plus event-wise precision/recall.
