#!/usr/bin/env bash
#SBATCH --job-name=sev3-exB
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Extra experiments (GPU B): per-architecture recipe fixes for EfficientNet-B0 / ViT-S, and an SDEdit-strength
# ablation (0.10) of the diffusion harmonisation (realism + classical benchmark).
set -uo pipefail
cd ~/cornea-work/sev3
export HF_HUB_OFFLINE=1
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
run() { n=$1; shift; $P scripts/nucleus_sev3_finetune.py --synth data/synth_v1 --out results/v1/finetune "$@" > logs/ex_$n.log 2>&1 && echo "OK $n $(date +%T)" || echo "FAILED $n $(date +%T)"; }
echo "start $(date +%T)"
run effb0_ce_lr1e-3   --arch efficientnet_b0 --head ce   --lr 1e-3 --epochs 25 --tag-suffix __lr1e-3_e25 &
run effb0_corn_lr1e-3 --arch efficientnet_b0 --head corn --lr 1e-3 --epochs 25 --tag-suffix __lr1e-3_e25 &
run vit_ce_lr2e-5     --arch vit_s_dinov2    --head ce   --lr 2e-5 --epochs 20 --tag-suffix __lr2e-5_e20 &
( $P scripts/nucleus_sev3_diffusion.py harmonise --strength 0.10 --batch 16 --dst data/synth_v2s10 > logs/ex_harm10.log 2>&1 && echo "harm10 done $(date +%T)"
  $P scripts/nucleus_sev3_embed.py --synth data/synth_v2s10 > logs/ex_embed10.log 2>&1 && echo "embed10 done $(date +%T)"
  OMP_NUM_THREADS=1 $P scripts/nucleus_sev3_features.py --synth data/synth_v2s10 --workers 8 > logs/ex_feat10.log 2>&1
  $P scripts/nucleus_sev3_realism.py --datasets data/synth_v1,data/synth_v2,data/synth_v2s10 --out results/realism_ablation.json > logs/ex_real10.log 2>&1 && echo "realism10 done $(date +%T)"
  OMP_NUM_THREADS=8 $P scripts/nucleus_sev3_benchmark.py --synth data/synth_v2s10 --out results/v2s10/classical > logs/ex_bench10.log 2>&1 && echo "bench10 done $(date +%T)" ) &
wait
echo EXB-DONE $(date +%T)
