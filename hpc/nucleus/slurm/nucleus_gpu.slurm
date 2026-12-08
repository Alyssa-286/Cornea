#!/usr/bin/env bash
#SBATCH --job-name=nucleus-finetune
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=hpc/nucleus/logs/%x_%A_%a.out
#SBATCH --error=hpc/nucleus/logs/%x_%A_%a.err
# Fine-tuning array job: one array task = one <arch, head> combination (see list_finetune_combos.sh).
#   STAGE=05 (CE heads, all archs):      sbatch --array=0-3 --export=ALL,STAGE=05 hpc/nucleus/slurm/nucleus_gpu.slurm
#   STAGE=06 (CORAL/CORN, severity only): sbatch --array=0-3 --export=ALL,STAGE=06 hpc/nucleus/slurm/nucleus_gpu.slurm
# Add %1 to the array range (e.g. --array=0-3%1) if only one GPU may be used at a time.
# A requeued or re-submitted task resumes from its completed folds and last epoch checkpoint.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
STAGE="${STAGE:?pass --export=ALL,STAGE=05 or STAGE=06}"
# refuse to silently train on CPU for hours if the GPU is not usable
CORNEA_REQUIRE_GPU=1 "${CORNEA_VENV:-$PWD/.venv_hpc}/bin/python" hpc/nucleus/scripts/cuda_check.py
case "$STAGE" in
  05) bash hpc/nucleus/scripts/05_transfer_learning.sh "${SLURM_ARRAY_TASK_ID:-0}" ;;
  06) bash hpc/nucleus/scripts/06_ordinal_experiments.sh "${SLURM_ARRAY_TASK_ID:-0}" ;;
  *) echo "unknown STAGE=$STAGE" >&2; exit 1 ;;
esac
