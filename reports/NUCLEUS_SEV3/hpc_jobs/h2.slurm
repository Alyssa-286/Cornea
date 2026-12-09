#!/usr/bin/env bash
#SBATCH --job-name=sev3-h2
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Second GPU: reverse-order harmonisation worker, then half of the v2 fine-tune sweep (concurrent processes).
set -uo pipefail
cd ~/cornea-work/sev3
export HF_HUB_OFFLINE=1
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
$P -c "import torch,os;f,t=torch.cuda.mem_get_info();print('CUDA_VISIBLE_DEVICES',os.environ.get('CUDA_VISIBLE_DEVICES'),'free',round(f/1e9,1),'GB',flush=True)"
until grep -qE "^saved|Traceback" logs/sev3-ddpm_4483.out; do sleep 15; done
grep -q "^saved" logs/sev3-ddpm_4483.out || { echo "DDPM training failed"; exit 1; }
echo "harmonise start $(date +%T)"
$P scripts/nucleus_sev3_diffusion.py harmonise --reverse --strength 0.25 --batch 16
echo "harmonise done $(date +%T)"
run() { n=$1; shift; $P scripts/nucleus_sev3_finetune.py --synth data/synth_v2 "$@" > logs/v2_ft_$n.log 2>&1 && echo "OK $n $(date +%T)" || echo "FAILED $n $(date +%T)"; }
run convnext_ce   --arch convnext_tiny --head ce   --out results/v2/finetune &
run vit_corn      --arch vit_s_dinov2  --head corn --out results/v2/finetune &
run convnext_corn_s2 --arch convnext_tiny --head corn --cv-seed 2 --out results/v2/finetune &
wait
echo H2-DONE $(date +%T)
