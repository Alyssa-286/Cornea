#!/usr/bin/env bash
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT_ROOT="${CORNEA_OUTPUT_ROOT:-$REPO_ROOT/runs}"
DATA_PATH="${CORNEA_ARCHIVE:-$REPO_ROOT/datasets/archive/drive-download-20261026T090122Z-1-001.zip}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
REPORT_DIR="${CORNEA_PREFLIGHT_DIR:-$OUTPUT_ROOT/preflight}"
mkdir -p "$REPORT_DIR"
REPORT="$REPORT_DIR/hpc_preflight_${STAMP}_$(hostname -s).txt"

{
  echo "Cornea SIT HPC preflight"
  echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host=$(hostname -f 2>/dev/null || hostname)"
  echo "user=$(id -un 2>/dev/null || echo unknown)"
  echo "repository=$REPO_ROOT"
  echo "dataset=$DATA_PATH"
  echo
  echo "== Host / Python =="
  uname -a 2>&1 || true
  python --version 2>&1 || true
  python - "$REPO_ROOT" <<'PY' 2>&1 || true
import importlib.util, importlib.metadata, json, platform, sys
from pathlib import Path
repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / 'src'))
print('python_executable=', sys.executable)
print('platform=', platform.platform())
for name in ('numpy', 'Pillow', 'scikit-learn', 'matplotlib', 'torch', 'transformers'):
    try: version = importlib.metadata.version(name)
    except Exception: version = 'not installed'
    print(f'{name}={version}')
try:
    import torch
    print('torch_cuda_available=', torch.cuda.is_available())
    print('torch_cuda_version=', torch.version.cuda)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()): print('cuda_device', i, torch.cuda.get_device_name(i))
except Exception as exc: print('torch_runtime_error=', repr(exc))
try:
    from cornea_ml.embeddings import discover_checkpoints
    print('checkpoint_discovery=', json.dumps(discover_checkpoints(repo / 'checkpoints')))
except Exception as exc: print('checkpoint_discovery_error=', repr(exc))
PY
  echo
  echo "== Slurm =="
  if command -v scontrol >/dev/null 2>&1; then scontrol ping 2>&1 || true; scontrol show partition gpu-nodes 2>&1 || true; scontrol show node sit-gpu 2>&1 || true; else echo "scontrol=unavailable"; fi
  if command -v sinfo >/dev/null 2>&1; then sinfo -p gpu-nodes -N -o '%N %P %a %l %D %C %G' 2>&1 || true; else echo "sinfo=unavailable"; fi
  if command -v squeue >/dev/null 2>&1; then squeue -u "${CORNEA_SLURM_USER:-gpuuser12}" 2>&1 || true; else echo "squeue=unavailable"; fi
  echo
  echo "== GPU =="
  if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi -L 2>&1 || true; nvidia-smi 2>&1 || true; else echo "nvidia-smi=unavailable (expected on a login node)"; fi
  echo
  echo "== Dataset / storage =="
  if [[ -r "$DATA_PATH" ]]; then ls -lh "$DATA_PATH"; else echo "dataset_not_readable=$DATA_PATH"; fi
  df -h "$REPO_ROOT" "$OUTPUT_ROOT" 2>&1 || true
  echo
  echo "== Checkpoints =="
  if [[ -d "$REPO_ROOT/checkpoints" ]]; then find "$REPO_ROOT/checkpoints" -maxdepth 2 -type f -printf '%p %s bytes\n' 2>&1; else echo "project_checkpoints=none"; fi
  echo
  echo "== Existing pilot runs =="
  if [[ -d "$OUTPUT_ROOT" ]]; then find "$OUTPUT_ROOT" -maxdepth 1 -type d -name 'pamr_group_pilot_*' -print 2>&1; else echo "pilot_runs=none"; fi
  echo
  echo "== Repository state =="
  if git -C "$REPO_ROOT" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git -C "$REPO_ROOT" rev-parse HEAD 2>&1 || true
    git -C "$REPO_ROOT" status --short --branch 2>&1 || true
  else
    echo "git_repository=no"
  fi
} | tee "$REPORT"

echo "Preflight report: $REPORT"
