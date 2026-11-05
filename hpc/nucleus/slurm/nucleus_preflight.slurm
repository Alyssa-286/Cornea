#!/usr/bin/env bash
#SBATCH --job-name=nucleus-preflight
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=hpc/nucleus/logs/%x_%j.out
#SBATCH --error=hpc/nucleus/logs/%x_%j.err
# GPU preflight ON THE COMPUTE NODE: nvidia-smi (driver/NVML), CUDA matmul, packages, checkpoints, dataset files.
# Submit from the repo root (no training, ~1 minute):
#   sbatch hpc/nucleus/slurm/nucleus_preflight.slurm
# Success: log ends with "PREFLIGHT OK" and "GPU PREFLIGHT OK"; sacct State COMPLETED, ExitCode 0:0.
# NVML / driver mismatch shows as "Failed to initialize NVML" below -> report to SIT admins; never change drivers.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} gpus=${CUDA_VISIBLE_DEVICES:-none} date=$(date -u +%FT%TZ)"
echo "== nvidia-smi"
if ! nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv; then
  echo "NVIDIA-SMI FAILED (driver/NVML problem on this node)"; nvidia-smi || true; exit 3
fi
nvidia-smi | head -5
echo "== CPU / RAM"
nproc; free -g | head -2
export CORNEA_REQUIRE_GPU=1
bash hpc/nucleus/scripts/00_preflight.sh
echo "GPU PREFLIGHT OK"
