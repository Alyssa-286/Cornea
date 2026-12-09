#!/usr/bin/env bash
#SBATCH --job-name=sev3-ddpm
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd ~/cornea-work/sev3
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
$P scripts/nucleus_sev3_diffusion.py train --minutes ${MINUTES:-75} --batch 16
$P scripts/nucleus_sev3_diffusion.py sample
$P scripts/nucleus_sev3_diffusion.py harmonise --strength ${STRENGTH:-0.25} --batch 16
