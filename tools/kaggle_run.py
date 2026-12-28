#!/usr/bin/env python
"""Local IDE -> Kaggle bridge: sync code, push kernel, poll, pull outputs.

Usage:
  python tools/kaggle_run.py sync
  python tools/kaggle_run.py run --job "telemetry.train --config configs/telemetry/lstm_ae.yaml"
  python tools/kaggle_run.py run --job "rl.train --config configs/rl/ppo_lander.yaml" --cpu --tag rl
  python tools/kaggle_run.py status [--tag rl]
  python tools/kaggle_run.py pull   [--tag rl]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "kaggle"
OUT = ROOT / "outputs" / "kaggle"
CODE_SLUG = "space-ai-code"
KERNEL_SLUG = "space-ai-train"
INCLUDE = ["src", "configs", "pyproject.toml", "wheels"]
POLL_SECONDS = 20
TERMINAL = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELED"}
FAIL = re.compile(
    r"\b(40[0-9]|50[0-9])\b|not found|forbidden|unauthorized|invalid|error|already exists|already in use",
    re.I,
)

RUNNER = """import importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path

JOB = json.loads(__JOB__)
IN = Path("/kaggle/input")
WORK = Path("/kaggle/working")
src = next(
    (p.parent for p in IN.rglob("pyproject.toml") if (p.parent / "src" / "space_ai").is_dir()),
    None,
)
if src is None:
    raise SystemExit("code dataset not found under /kaggle/input")
code = Path("/tmp/code")
shutil.copytree(src, code, dirs_exist_ok=True)
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(code)]
)
if JOB and JOB[0].startswith(("rl.", "fault_aware.")):
    missing = [pkg for pkg in ("gymnasium", "stable_baselines3") if importlib.util.find_spec(pkg) is None]
    if missing:
        wheels = code / "wheels"
        if wheels.is_dir():
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "--no-index", "--find-links", str(wheels), "--no-deps", *missing]
            )
        else:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-build-isolation", *missing])
out = WORK / "outputs"
out.mkdir(exist_ok=True)
env = {**os.environ, "SPACE_AI_DATA_DIR": "/tmp/data", "PYTHONUNBUFFERED": "1"}
subprocess.check_call(
    [sys.executable, "-m", "space_ai.cli", *JOB, "--out", str(out)], env=env, cwd=str(code)
)
"""


def load_env() -> None:
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def username() -> str:
    u = os.environ.get("KAGGLE_USERNAME")
    if u:
        return u
    f = Path.home() / ".kaggle" / "kaggle.json"
    if f.exists():
        return json.loads(f.read_text())["username"]
    sys.exit("Set KAGGLE_USERNAME and KAGGLE_KEY in .env, or create ~/.kaggle/kaggle.json")


def kaggle(*args: str) -> tuple[int, str]:
    p = subprocess.run(["kaggle", *args], text=True, capture_output=True)
    return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()


def kernel_slug(tag: str | None) -> str:
    return f"{KERNEL_SLUG}-{tag}" if tag else KERNEL_SLUG


def kernel_ref(tag: str | None) -> str:
    return f"{username()}/{kernel_slug(tag)}"


def wait_dataset_ready(ref: str, timeout: int = 600) -> None:
    time.sleep(20)  # avoid reading the status of the previous version
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, text = kaggle("datasets", "status", ref)
        if "ready" in text.lower():
            return
        time.sleep(10)
    sys.exit("code dataset not ready in time")


def sync() -> None:
    user = username()
    d = BUILD / "code"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache", "*.egg-info")
    for item in INCLUDE:
        s = ROOT / item
        if s.is_dir():
            shutil.copytree(s, d / item, ignore=ignore)
        elif s.exists():
            shutil.copy2(s, d / item)
    ref = f"{user}/{CODE_SLUG}"
    (d / "dataset-metadata.json").write_text(
        json.dumps({"title": CODE_SLUG, "id": ref, "licenses": [{"name": "CC0-1.0"}]}, indent=2)
    )
    msg = f"sync {datetime.now():%Y-%m-%d %H:%M:%S}"
    rc, text = kaggle("datasets", "version", "-p", str(d), "-m", msg, "--dir-mode", "zip")
    if rc != 0 or FAIL.search(text):
        print("version failed, trying create:\n", text)
        rc, text = kaggle("datasets", "create", "-p", str(d), "--dir-mode", "zip")
        if rc != 0 or FAIL.search(text):
            sys.exit(f"dataset sync failed:\n{text}")
    print(text)
    wait_dataset_ready(ref)
    print("code synced:", ref)


def push(job: list[str], gpu: bool, tag: str | None) -> None:
    user = username()
    d = BUILD / "kernel"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    (d / "runner.py").write_text(RUNNER.replace("__JOB__", json.dumps(json.dumps(job))))
    slug = kernel_slug(tag)
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": [
            f"{user}/{CODE_SLUG}",
            "patrickfleith/nasa-anomaly-detection-dataset-smap-msl",
        ],
        "competition_sources": [],
        "kernel_sources": [],
    }
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    rc, text = kaggle("kernels", "push", "-p", str(d))
    if rc != 0 or "successfully pushed" not in text.lower():
        sys.exit(f"kernel push failed:\n{text}")
    print(text)


def status(tag: str | None) -> str:
    _, text = kaggle("kernels", "status", kernel_ref(tag))
    m = re.search(r'status "([^"]+)"', text)
    return m.group(1).split(".")[-1] if m else f"UNKNOWN ({text[:120]})"


def poll(tag: str | None, timeout_min: int) -> str:
    t0, last = time.time(), None
    while True:
        s = status(tag)
        if s != last:
            print(f"[{int(time.time() - t0) // 60:>3} min] {s}")
            last = s
        if s in TERMINAL:
            return s
        if time.time() - t0 > timeout_min * 60:
            print("timeout: kernel may still run on Kaggle. Use `pull` later.")
            return "TIMEOUT"
        time.sleep(POLL_SECONDS)


def pull(tag: str | None, name: str | None = None) -> Path:
    dest = OUT / (name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    dest.mkdir(parents=True, exist_ok=True)
    _, text = kaggle("kernels", "output", kernel_ref(tag), "-p", str(dest))
    print(text)
    print("outputs ->", dest)
    return dest


def main() -> None:
    load_env()
    if not shutil.which("kaggle"):
        sys.exit("kaggle CLI not found. Run: pip install kaggle")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sync")
    r = sub.add_parser("run")
    r.add_argument(
        "--job",
        required=True,
        help='e.g. "telemetry.train --config configs/telemetry/lstm_ae.yaml"',
    )
    r.add_argument("--cpu", action="store_true", help="no GPU (use for RL)")
    r.add_argument("--no-sync", action="store_true")
    r.add_argument("--no-wait", action="store_true")
    r.add_argument("--tag", default=None, help="separate kernel slug so 2 jobs can run in parallel")
    r.add_argument("--timeout-min", type=int, default=600)
    for name in ("status", "pull"):
        p = sub.add_parser(name)
        p.add_argument("--tag", default=None)
    a = ap.parse_args()

    if a.cmd == "sync":
        sync()
    elif a.cmd == "status":
        print(status(a.tag))
    elif a.cmd == "pull":
        pull(a.tag)
    elif a.cmd == "run":
        if not a.no_sync:
            sync()
        push(shlex.split(a.job), gpu=not a.cpu, tag=a.tag)
        if a.no_wait:
            print("pushed. check with: python tools/kaggle_run.py status")
            return
        s = poll(a.tag, a.timeout_min)
        label = re.sub(r"[^a-z0-9]+", "-", a.job.split()[0].lower())
        pull(a.tag, name=f"{datetime.now():%Y%m%d-%H%M%S}-{label}")
        if s != "COMPLETE":
            sys.exit(f"run ended with status {s}. Read the .log file in the pulled outputs.")


if __name__ == "__main__":
    main()
