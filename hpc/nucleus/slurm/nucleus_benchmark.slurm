#!/usr/bin/env bash
#SBATCH --job-name=nucleus-classical
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=hpc/nucleus/logs/%x_%j.out
#SBATCH --error=hpc/nucleus/logs/%x_%j.err
# Stages 02 (features + frozen embeddings, GPU) -> 03 (classical benchmark, CPU-heavy, full grid) -> 04 (DINOv2 export).
#   sbatch hpc/nucleus/slurm/nucleus_benchmark.slurm
# Re-submitting after a failure is safe: the feature cache is reused and a new timestamped classical run is created.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
export CORNEA_JOBS="${SLURM_CPUS_PER_TASK:-8}"
bash hpc/nucleus/scripts/02_feature_extraction.sh
bash hpc/nucleus/scripts/03_classical_benchmark.sh
bash hpc/nucleus/scripts/04_dinov2_embeddings.sh
