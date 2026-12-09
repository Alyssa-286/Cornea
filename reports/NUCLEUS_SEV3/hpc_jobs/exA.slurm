#!/usr/bin/env bash
#SBATCH --job-name=sev3-exA
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Extra v1 experiments (GPU A): CE repeats and a larger backbone, run concurrently.
set -uo pipefail
cd ~/cornea-work/sev3
export HF_HUB_OFFLINE=1
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
run() { n=$1; shift; $P scripts/nucleus_sev3_finetune.py --synth data/synth_v1 --out results/v1/finetune "$@" > logs/ex_$n.log 2>&1 && echo "OK $n $(date +%T)" || echo "FAILED $n $(date +%T)"; }
echo "start $(date +%T)"
run convnext_ce_s1   --arch convnext_tiny  --head ce   --cv-seed 1 &
run convnext_ce_s2   --arch convnext_tiny  --head ce   --cv-seed 2 &
run convnext_s_corn  --arch convnext_small --head corn &
wait
echo EXA-DONE $(date +%T)
