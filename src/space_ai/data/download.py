"""NASA Telemanom SMAP/MSL download, SHA-256 verification, and cache manager."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from space_ai.common.io import ensure_dir, save_json
from space_ai.common.paths import data_dir

DATA_ZIP_URL = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
LABELS_CSV_URL = (
    "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(root: Path) -> dict[str, Any]:
    """Build SHA-256 manifest for all cached data files under `root`."""
    files: dict[str, dict[str, Any]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(root).as_posix()
            files[rel] = {"sha256": sha256_file(p), "size": p.stat().st_size}
    return {"files": files}


def verify_manifest(root: Path) -> bool:
    """Verify cached files against `manifest.json`."""
    manifest_path = root / "manifest.json"
    labels_path = root / "labeled_anomalies.csv"
    if not manifest_path.exists() or not labels_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files", {})
        if not files:
            return False
        for rel, meta in files.items():
            fp = root / rel
            if not fp.exists():
                return False
            if sha256_file(fp) != meta["sha256"]:
                return False
        return True
    except Exception:
        return False


def generate_synthetic_smap_msl(
    root: Path,
    channel_id: str = "SMK-1",
    n_features: int = 25,
    train_len: int = 800,
    test_len: int = 400,
    seed: int = 0,
) -> Path:
    """Create a deterministic synthetic SMAP/MSL-compatible dataset for smoke tests."""
    ensure_dir(root / "train")
    ensure_dir(root / "test")
    rng = np.random.default_rng(seed)

    def _make_series(length: int) -> np.ndarray:
        t = np.linspace(0.0, 12.0 * np.pi, length, dtype=np.float32)
        signal = 0.7 * np.sin(t) + 0.3 * np.cos(0.37 * t) + 0.05 * rng.normal(size=length)
        cmds = rng.integers(0, 2, size=(length, n_features - 1)).astype(np.float32)
        arr = np.column_stack([signal.astype(np.float32), cmds])
        return arr

    train_arr = _make_series(train_len)
    test_arr = _make_series(test_len)
    # Inject two clear anomalous intervals into test channel 0
    anomalies = [[120, 155], [270, 305]]
    for start, end in anomalies:
        test_arr[start : end + 1, 0] += 3.5

    np.save(root / "train" / f"{channel_id}.npy", train_arr)
    np.save(root / "test" / f"{channel_id}.npy", test_arr)

    with (root / "labeled_anomalies.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["chan_id", "spacecraft", "anomaly_sequences", "class", "num_values"])
        writer.writerow([channel_id, "SMAP", str(anomalies), "[point]", str(test_len)])

    manifest = build_manifest(root)
    manifest["synthetic"] = True
    save_json(manifest, root / "manifest.json")
    return root


def _extract_data_zip(zip_path: Path, root: Path) -> None:
    """Extract `train/*.npy` and `test/*.npy` regardless of outer directory prefix."""
    ensure_dir(root / "train")
    ensure_dir(root / "test")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            parts = Path(member.filename).parts
            for split in ("train", "test"):
                if split in parts and member.filename.endswith(".npy"):
                    idx = parts.index(split)
                    rel = Path(*parts[idx:])
                    if len(rel.parts) == 2:
                        target = root / rel
                        with zf.open(member) as src, target.open("wb") as dst:
                            shutil.copyfileobj(src, dst)


def download_smap_msl(
    target_dir: Path | None = None,
    force: bool = False,
    allow_synthetic_fallback: bool = False,
    logger: Any | None = None,
) -> Path:
    """Download, verify, and cache NASA SMAP/MSL Telemanom dataset."""
    root = target_dir or (data_dir() / "smap_msl")
    ensure_dir(root)

    if not force and verify_manifest(root):
        if logger:
            logger.info("Using verified cached dataset at %s", root)
        return root

    zip_path = root / "data.zip"
    labels_path = root / "labeled_anomalies.csv"
    try:
        if logger:
            logger.info("Downloading Telemanom data archive from %s", DATA_ZIP_URL)
        urllib.request.urlretrieve(DATA_ZIP_URL, zip_path)
        _extract_data_zip(zip_path, root)
        if zip_path.exists():
            zip_path.unlink()

        if logger:
            logger.info("Downloading labeled_anomalies.csv from %s", LABELS_CSV_URL)
        urllib.request.urlretrieve(LABELS_CSV_URL, labels_path)

        manifest = build_manifest(root)
        manifest["synthetic"] = False
        save_json(manifest, root / "manifest.json")
        if not verify_manifest(root):
            raise RuntimeError("Dataset manifest verification failed immediately after download.")
        if logger:
            logger.info("Verified %d cached files at %s", len(manifest["files"]), root)
        return root
    except Exception as exc:
        if zip_path.exists():
            zip_path.unlink()
        if allow_synthetic_fallback:
            if logger:
                logger.warning(
                    "Download failed (%s); generating synthetic smoke dataset at %s", exc, root
                )
            return generate_synthetic_smap_msl(root)
        raise RuntimeError(f"Failed to download NASA SMAP/MSL dataset: {exc}") from exc


def run_download(cfg: dict[str, Any], out_dir: Path, logger: Any) -> dict[str, Any]:
    """CLI handler for `data.download`."""
    allow_synth = bool(cfg.get("allow_synthetic_fallback", False))
    root = download_smap_msl(
        allow_synthetic_fallback=allow_synth,
        logger=logger,
    )
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return {
        "data_root": str(root),
        "n_files": len(manifest.get("files", {})),
        "synthetic": bool(manifest.get("synthetic", False)),
    }
