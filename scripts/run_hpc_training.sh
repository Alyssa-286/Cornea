#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CORNEA_REPO_ROOT="$REPO_ROOT"
CORNEA_ARCHIVE="${CORNEA_ARCHIVE:-$REPO_ROOT/datasets/archive/drive-download-20261026T090122Z-1-001.zip}"
CORNEA_OUTPUT_ROOT="${CORNEA_OUTPUT_ROOT:-$REPO_ROOT/runs}"
CORNEA_CPUS="${CORNEA_CPUS:-4}"
CORNEA_MEMORY="${CORNEA_MEMORY:-16G}"
CORNEA_TIME="${CORNEA_TIME:-02:00:00}"
export CORNEA_REPO_ROOT CORNEA_ARCHIVE CORNEA_OUTPUT_ROOT

if [[ ! -r "$CORNEA_ARCHIVE" ]]; then
  echo "Archive is not readable: $CORNEA_ARCHIVE" >&2
  exit 2
fi
if ! command -v srun >/dev/null 2>&1; then
  echo "srun is unavailable. Run this script from the configured SIT login/controller." >&2
  exit 2
fi
if ! command -v scontrol >/dev/null 2>&1 || ! scontrol ping >/dev/null 2>&1; then
  echo "Slurm controller did not respond. No job was launched." >&2
  exit 2
fi
if ! sinfo -p gpu-nodes >/dev/null 2>&1; then
  echo "Partition gpu-nodes could not be queried. No job was launched." >&2
  exit 2
fi
SLURM_USER="${CORNEA_SLURM_USER:-gpuuser12}"
if ! command -v squeue >/dev/null 2>&1; then
  echo "squeue is unavailable, so existing jobs cannot be checked. No job was launched." >&2
  exit 2
fi
EXISTING_JOB="$(squeue -h -u "$SLURM_USER" -n cornea-pilot 2>/dev/null || true)"
if [[ -n "$EXISTING_JOB" ]]; then
  echo "An existing cornea-pilot job is already queued or running for $SLURM_USER. Review it before launching another." >&2
  squeue -u "$SLURM_USER"
  exit 3
fi
mkdir -p "$CORNEA_OUTPUT_ROOT"
EXISTING_RUN="$(find "$CORNEA_OUTPUT_ROOT" -maxdepth 1 -type d -name 'pamr_group_pilot_*' -print -quit 2>/dev/null || true)"
if [[ -n "${CORNEA_RESUME_RUN:-}" ]]; then
  RESUME_PATH="$(cd "$CORNEA_RESUME_RUN" 2>/dev/null && pwd || true)"
  OUTPUT_PATH="$(cd "$CORNEA_OUTPUT_ROOT" && pwd)"
  if [[ -z "$RESUME_PATH" || "$RESUME_PATH" != "$OUTPUT_PATH"/* || ! -f "$RESUME_PATH/progress.json" ]]; then
    echo "CORNEA_RESUME_RUN must be an existing run with progress.json under CORNEA_OUTPUT_ROOT." >&2
    exit 2
  fi
elif [[ -n "$EXISTING_RUN" ]]; then
  if [[ "${CORNEA_ALLOW_NEW_RUN:-0}" != "1" ]]; then
    echo "An existing pilot run was found at $EXISTING_RUN. Set CORNEA_RESUME_RUN to resume it, or CORNEA_ALLOW_NEW_RUN=1 to start a separate uniquely named run after review." >&2
    exit 3
  fi
fi

python "$REPO_ROOT/scripts/audit_dataset.py" --archive "$CORNEA_ARCHIVE" --project-root "$REPO_ROOT"
python -m pytest -q "$REPO_ROOT/tests"
severity_status=0
python "$REPO_ROOT/scripts/train_severity.py" --archive "$CORNEA_ARCHIVE" --project-root "$REPO_ROOT" || severity_status=$?
if [[ "${severity_status:-0}" -eq 2 ]]; then
  echo "Four-class severity training is blocked by missing expert labels; the separate group pilot will run." >&2
elif [[ "$severity_status" -ne 0 ]]; then
  echo "Severity label validation failed unexpectedly (exit $severity_status). No training allocation was launched." >&2
  exit "$severity_status"
fi

echo "Launching one verified-path srun request on gpu-nodes. No Slurm account is specified."
srun --job-name=cornea-pilot --partition=gpu-nodes --gres=gpu:1 --cpus-per-task="$CORNEA_CPUS" --mem="$CORNEA_MEMORY" --time="$CORNEA_TIME" --export=ALL \
  bash -c 'cd "$CORNEA_REPO_ROOT" && bash scripts/hpc_preflight.sh && if [[ -n "${CORNEA_RESUME_RUN:-}" ]]; then python scripts/train_group_pilot.py --archive "$CORNEA_ARCHIVE" --project-root "$CORNEA_REPO_ROOT" --output-root "$CORNEA_OUTPUT_ROOT" --resume "$CORNEA_RESUME_RUN"; else python scripts/train_group_pilot.py --archive "$CORNEA_ARCHIVE" --project-root "$CORNEA_REPO_ROOT" --output-root "$CORNEA_OUTPUT_ROOT"; fi'
