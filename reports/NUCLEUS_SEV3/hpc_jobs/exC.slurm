#!/usr/bin/env bash
#SBATCH --job-name=sev3-exC
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Repeats (cv-seed 1, 2) of the two strongest follow-up recipes, to check that their gain is stable across fold splits.
set -uo pipefail
cd ~/cornea-work/sev3
export HF_HUB_OFFLINE=1
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
run() { n=$1; shift; $P scripts/nucleus_sev3_finetune.py --synth data/synth_v1 --out results/v1/finetune "$@" > logs/ex_$n.log 2>&1 && echo "OK $n $(date +%T)" || echo "FAILED $n $(date +%T)"; }
echo "start $(date +%T)"
run vit_ce_lr2e-5_s1 --arch vit_s_dinov2 --head ce --lr 2e-5 --epochs 20 --tag-suffix __lr2e-5_e20 --cv-seed 1 &
run vit_ce_lr2e-5_s2 --arch vit_s_dinov2 --head ce --lr 2e-5 --epochs 20 --tag-suffix __lr2e-5_e20 --cv-seed 2 &
run convnext_s_corn_s1 --arch convnext_small --head corn --cv-seed 1 &
run convnext_s_corn_s2 --arch convnext_small --head corn --cv-seed 2 &
wait
echo EXC-DONE $(date +%T)
