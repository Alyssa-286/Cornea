#!/usr/bin/env bash
# Safe submission wrapper for the Nucleus job. Run on the SIT login/controller node:
#   bash scripts/hpc/nucleus_submit.sh            (add sbatch overrides after it, e.g. --time=02:00:00 --mem=16G)
# Never cancels or modifies other jobs; refuses to submit when a cornea-nucleus job already exists.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
SLURM_USER="${CORNEA_SLURM_USER:-$USER}"
for c in sbatch squeue scontrol sinfo; do
  command -v "$c" >/dev/null 2>&1 || { echo "$c unavailable: run this on the SIT login/controller node. Nothing submitted." >&2; exit 2; }
done
scontrol ping >/dev/null 2>&1 || { echo "Slurm controller did not respond. Nothing submitted." >&2; exit 2; }
sinfo -p gpu-nodes >/dev/null 2>&1 || { echo "Partition gpu-nodes not queryable; pass --partition=<live partition>. Nothing submitted." >&2; exit 2; }
EXISTING="$(squeue -h -u "$SLURM_USER" -n cornea-nucleus 2>/dev/null || true)"
if [[ -n "$EXISTING" ]]; then
  echo "A cornea-nucleus job already exists for $SLURM_USER - review it first:" >&2; squeue -u "$SLURM_USER"; exit 3
fi
[[ -x "${CORNEA_VENV:-$REPO_ROOT/.venv_hpc}/bin/python" ]] || { echo "Run scripts/hpc/nucleus_setup_env.sh first." >&2; exit 2; }
mkdir -p runs/slurm
echo "Current jobs for $SLURM_USER (left untouched):"; squeue -u "$SLURM_USER" || true
JOB_ID="$(sbatch --parsable --export=ALL,CORNEA_REPO_ROOT="$REPO_ROOT" "$@" scripts/hpc/nucleus_job.sbatch)"
echo "$(date -u +%FT%TZ) submitted job $JOB_ID: sbatch $* scripts/hpc/nucleus_job.sbatch" | tee -a runs/slurm/submissions.log
echo "Follow with: squeue -j $JOB_ID ; tail -f runs/slurm/nucleus_${JOB_ID}.out"
