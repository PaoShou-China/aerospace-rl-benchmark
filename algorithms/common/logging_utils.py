"""Unified reproducibility metadata and structured JSONL metric logging.

Addresses two benchmark-framework gaps:
  1. ``collect_repro_metadata()`` records git SHA, dirty flag, Python/PyTorch/
     Genesis versions, and GPU name into every ``run.json`` / eval report.
  2. ``MetricLogger`` provides an algorithm-agnostic structured ``metrics.jsonl``
     sink so PPO, FlashSAC, BC, and external learners write identical curves.
"""
from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def collect_repro_metadata(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Collect lightweight software/hardware/git provenance for reproducibility."""
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    git_sha = None
    git_dirty = None
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL
        ).decode().strip()
        git_dirty = bool(dirty_out)
    except Exception:
        pass

    torch_ver = None
    cuda_ver = None
    gpu_name = None
    try:
        import torch

        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    genesis_ver = None
    try:
        import genesis

        genesis_ver = getattr(genesis, "__version__", "installed")
    except Exception:
        pass

    return {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "python": platform.python_version(),
        "platform": sys.platform,
        "torch": torch_ver,
        "cuda": cuda_ver,
        "gpu": gpu_name,
        "genesis": genesis_ver,
    }


class MetricLogger:
    """Append-only structured ``metrics.jsonl`` logger for any RL/GNC runner."""

    def __init__(self, out_dir: str | Path, filename: str = "metrics.jsonl"):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.out_dir / filename

    def log(self, step: int, metrics: dict[str, Any]) -> None:
        rec = {"step": int(step), **metrics}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=float) + "\n")
