#!/usr/bin/env bash
#SBATCH --job-name=cornea-nucleus
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=runs/slurm/nucleus_%j.out
#SBATCH --error=runs/slurm/nucleus_%j.err
# Full Nucleus pipeline on one compute node. Submit ONLY through scripts/hpc/nucleus_submit.sh (it performs the safety checks).
# No account is set; partition / resources are the historical SIT values and must match the live policy (override with sbatch flags).
set -euo pipefail
REPO_ROOT="${CORNEA_REPO_ROOT:-$SLURM_SUBMIT_DIR}"
cd "$REPO_ROOT"
# shellcheck disable=SC1091
source "${CORNEA_VENV:-$REPO_ROOT/.venv_hpc}/bin/activate"
export TORCH_HOME="${TORCH_HOME:-$REPO_ROOT/hpc_cache/torch}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # never download on compute nodes
export CORNEA_DEVICE="${CORNEA_DEVICE:-cuda}"            # falls back to CPU automatically
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
JOBS="${CORNEA_JOBS:-${SLURM_CPUS_PER_TASK:-8}}"
OUT="${CORNEA_OUTPUT_ROOT:-$REPO_ROOT/runs_hpc}"
mkdir -p "$OUT" runs/slurm

echo "job $SLURM_JOB_ID on $(hostname) | jobs=$JOBS | device=$CORNEA_DEVICE | out=$OUT"
bash scripts/hpc/nucleus_preflight.sh
python scripts/nucleus_audit.py
python scripts/nucleus_augment.py --policy standard8 --seed 42
python -m pytest -q tests/test_nucleus.py -k "not export"
python scripts/nucleus_benchmark.py --task severity --output-root "$OUT"        # writes the blocker until expert labels exist
python scripts/nucleus_benchmark.py --task condition --full-grid --jobs "$JOBS" --output-root "$OUT"
echo "done: $(cat "$OUT/LATEST_nucleus_condition.txt")"
echo "Copy the run folder back and compare with the laptop run before exporting (see docs/HPC_NUCLEUS_RUNBOOK.md)."
