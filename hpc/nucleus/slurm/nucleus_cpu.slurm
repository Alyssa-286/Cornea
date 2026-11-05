#!/usr/bin/env bash
#SBATCH --job-name=nucleus-prep
#SBATCH --partition=gpu-nodes
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=hpc/nucleus/logs/%x_%j.out
#SBATCH --error=hpc/nucleus/logs/%x_%j.err
# Stages 00 (preflight) + 01 (dataset validation). No GPU requested. Submit from the repo root:
#   sbatch hpc/nucleus/slurm/nucleus_cpu.slurm
# Exit 2 = severity blocked by missing expert labels (dependent jobs submitted with afterok will not start).
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
bash hpc/nucleus/scripts/00_preflight.sh
bash hpc/nucleus/scripts/01_dataset_validation.sh
