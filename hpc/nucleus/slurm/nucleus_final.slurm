#!/usr/bin/env bash
#SBATCH --job-name=nucleus-final
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=hpc/nucleus/logs/%x_%j.out
#SBATCH --error=hpc/nucleus/logs/%x_%j.err
# Stages 07 (comparison + selection) -> 08 (final training) -> 09 (export + fresh-process smoke test).
#   sbatch hpc/nucleus/slurm/nucleus_final.slurm
#   sbatch --export=ALL,ALLOW_PARTIAL=1 hpc/nucleus/slurm/nucleus_final.slurm   # compare even if a fine-tune run failed
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
bash hpc/nucleus/scripts/07_model_comparison.sh
bash hpc/nucleus/scripts/08_final_training.sh
bash hpc/nucleus/scripts/09_export_model.sh
