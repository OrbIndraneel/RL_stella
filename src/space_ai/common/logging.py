"""Unified stdout + file logger."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from space_ai.common.io import ensure_dir


def setup_logger(log_path: str | Path | None = None, name: str = "space_ai") -> logging.Logger:
    """Configure a logger writing to stdout and optionally `log_path`."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # Clear existing handlers so repeated CLI calls do not duplicate output.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_path is not None:
        p = Path(log_path)
        ensure_dir(p.parent)
        file_handler = logging.FileHandler(p, mode="a", encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger
