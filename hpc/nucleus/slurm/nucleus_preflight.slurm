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
# Success: log ends with "PREFLIGHT OK" and "GPU PREFLIGHT OK"; squeue shows it gone, exit 0 in the log.
# The GATE is the CUDA matmul in cuda_check.py (via 00_preflight.sh with CORNEA_REQUIRE_GPU=1), not nvidia-smi.
# On sit-gpu (2026-11-06) NVML reports "Driver/library version mismatch" (kernel module 580.173.02 vs userspace
# libnvidia-ml 580.178.04): nvidia-smi fails but CUDA compute works. That is a WARNING for the SIT admins; never change drivers.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}"
echo "host=$(hostname) job=${SLURM_JOB_ID:-} gpus=${CUDA_VISIBLE_DEVICES:-none} date=$(date -u +%FT%TZ)"
echo "== nvidia-smi (monitoring only)"
if nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv; then
  nvidia-smi | head -5
else
  echo "WARNING: nvidia-smi/NVML unavailable on this node (report to SIT admins); continuing - CUDA is tested below"
  head -1 /proc/driver/nvidia/version 2>/dev/null || true
fi
echo "== CPU / RAM"
nproc; free -g | head -2
export CORNEA_REQUIRE_GPU=1
bash hpc/nucleus/scripts/00_preflight.sh
echo "GPU PREFLIGHT OK"
