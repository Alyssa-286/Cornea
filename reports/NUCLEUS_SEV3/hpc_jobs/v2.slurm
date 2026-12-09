#!/usr/bin/env bash
#SBATCH --job-name=sev3-v2
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd ~/cornea-work/sev3
export HF_HUB_OFFLINE=1
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
OMP_NUM_THREADS=1 $P scripts/nucleus_sev3_features.py --synth data/synth_v2 --workers 30
$P scripts/nucleus_sev3_embed.py --synth data/synth_v2
OMP_NUM_THREADS=8 $P scripts/nucleus_sev3_benchmark.py --synth data/synth_v2 --out results/v2/classical
OMP_NUM_THREADS=8 $P scripts/nucleus_sev3_domain_shift.py --synth data/synth_v2 --out results/v2/domain_shift.json
$P scripts/nucleus_sev3_realism.py --datasets data/synth_v1,data/synth_v2 --out results/realism_v2.json
for combo in convnext_tiny:corn convnext_tiny:ce vit_s_dinov2:corn; do
  arch=${combo%%:*}; head=${combo##*:}
  $P scripts/nucleus_sev3_finetune.py --synth data/synth_v2 --arch $arch --head $head --out results/v2/finetune || echo "FAILED $combo"
done
echo V2-ALL-DONE
