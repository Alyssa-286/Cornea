"""Run provenance written by every Nucleus training/evaluation entry point (local or Slurm).

Records: git commit (or the bundle's GIT_COMMIT file when the repo was shipped without .git), SHA-256 of the
image manifest and the label file, software versions, host, Slurm job, GPU details, seeds and the command.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import NUCLEUS_ROOT, PROJECT_ROOT


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_commit() -> dict[str, Any]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT, capture_output=True,
                               text=True, timeout=20)
        if sha.returncode == 0:
            return {"commit": sha.stdout.strip(), "dirty": bool(dirty.stdout.strip()), "source": "git"}
    except (OSError, subprocess.SubprocessError):
        pass
    marker = PROJECT_ROOT / "GIT_COMMIT"  # written by the HPC bundle builder
    if marker.is_file():
        return {"commit": marker.read_text(encoding="utf-8").strip(), "dirty": None, "source": "bundle GIT_COMMIT file"}
    return {"commit": None, "dirty": None, "source": "unavailable"}


def _version(mod: str) -> str | None:
    try:
        m = __import__(mod)
        return getattr(m, "__version__", "unknown")
    except Exception:  # noqa: BLE001 - optional packages
        return None


def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import torch
        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["devices"] = [{"index": i, "name": torch.cuda.get_device_name(i),
                                "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 1)}
                               for i in range(torch.cuda.device_count())]
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        if smi.returncode == 0:
            info["nvidia_smi"] = smi.stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        info["nvidia_smi"] = None
    return info


def collect(seeds: list[int] | None = None, config: dict[str, Any] | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest = NUCLEUS_ROOT / "manifests" / "nucleus_image_manifest.csv"
    labels = NUCLEUS_ROOT / "annotations" / "nucleus_labels.csv"
    return {
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "command": [sys.executable, *sys.argv],
        "host": socket.gethostname(), "platform": platform.platform(), "python": platform.python_version(),
        "git": git_commit(),
        "dataset": {"image_manifest": str(manifest.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "image_manifest_sha256": sha256_file(manifest),
                    "labels": str(labels.relative_to(PROJECT_ROOT)).replace("\\", "/"), "labels_sha256": sha256_file(labels)},
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_") and k in (
            "SLURM_JOB_ID", "SLURM_JOB_NAME", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
            "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_SUBMIT_DIR")},
        "software": {m: _version(m) for m in ("numpy", "scipy", "sklearn", "PIL", "torch", "torchvision", "transformers", "xgboost", "joblib")},
        "gpu": gpu_info(),
        "env": {k: os.environ.get(k) for k in ("CORNEA_DEVICE", "CORNEA_OFFLINE", "TORCH_HOME", "HF_HUB_OFFLINE", "OMP_NUM_THREADS")},
        "seeds": seeds, "config": config or {}, **(extra or {}),
    }


def write(path: Path, **kwargs: Any) -> dict[str, Any]:
    data = collect(**kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return data
