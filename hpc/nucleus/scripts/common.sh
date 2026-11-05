#!/usr/bin/env bash
# Shared setup for every Nucleus stage script. Source it:  source "$(dirname "$0")/common.sh"
# Never touches system Python, drivers, CUDA or other users' jobs.
set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="${CORNEA_REPO_ROOT:-$(cd "$HPC_DIR/../.." && pwd)}"
cd "$REPO_ROOT"

VENV="${CORNEA_VENV:-$REPO_ROOT/.venv_hpc}"
if [[ -f "$VENV/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
elif [[ "${CORNEA_ALLOW_NO_VENV:-0}" != "1" ]]; then
  echo "ERROR: virtual environment not found at $VENV. Run: bash scripts/hpc/nucleus_setup_env.sh" >&2
  exit 3
fi
PY="${CORNEA_PYTHON:-python}"

cfg() { "$PY" "$HPC_DIR/scripts/cfg.py" "$1"; }

TASK="$(cfg task)"
OUT="$REPO_ROOT/$(cfg output_root)"
LOG_DIR="$HPC_DIR/logs"
STAGE_DIR="$OUT/stages"
mkdir -p "$OUT" "$LOG_DIR" "$STAGE_DIR"

# offline compute nodes: everything must come from the staged cache
export TORCH_HOME="${TORCH_HOME:-$REPO_ROOT/hpc_cache/torch}"
export CORNEA_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CORNEA_DEVICE="${CORNEA_DEVICE:-cuda}"        # scripts fall back to CPU when CUDA is not visible
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1

STAGE_NAME="${STAGE_NAME:-$(basename "$0" .sh)}"
log() { echo "[$(date -u +%FT%TZ)] [$STAGE_NAME] $*"; }

# Stage bookkeeping: <stage>.running while active, <stage>.done / <stage>.failed when finished (with job id + exit code).
MARKER="$STAGE_DIR/$STAGE_NAME${SLURM_ARRAY_TASK_ID:+_$SLURM_ARRAY_TASK_ID}"
_stage_marker() {
  local state="$1" code="${2:-0}"
  rm -f "$MARKER.running"
  printf '{"stage":"%s","state":"%s","exit_code":%s,"task":"%s","job":"%s","array_task":"%s","host":"%s","utc":"%s"}\n' \
    "$STAGE_NAME" "$state" "$code" "$TASK" "${SLURM_JOB_ID:-none}" "${SLURM_ARRAY_TASK_ID:-}" "$(hostname)" "$(date -u +%FT%TZ)" \
    > "$MARKER.$state"
}
_on_exit() {
  local code=$?
  if [[ $code -eq 0 ]]; then _stage_marker done 0; log "finished OK";
  elif [[ $code -eq 2 ]]; then _stage_marker blocked 2; log "BLOCKED (exit 2) - see messages above";
  else _stage_marker failed "$code"; log "FAILED with exit code $code"; fi
}
trap _on_exit EXIT
rm -f "$MARKER.done" "$MARKER.failed" "$MARKER.blocked"   # a re-run replaces the previous outcome of this stage
touch "$MARKER.running"
cp -f "$HPC_DIR/config/nucleus_experiment.yaml" "$OUT/nucleus_experiment.used.yaml"
log "task=$TASK out=$OUT device=$CORNEA_DEVICE TORCH_HOME=$TORCH_HOME job=${SLURM_JOB_ID:-interactive} host=$(hostname)"
