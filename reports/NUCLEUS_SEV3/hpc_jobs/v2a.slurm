#!/usr/bin/env bash
#SBATCH --job-name=sev3-v2a
#SBATCH --partition=gpu-nodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=40
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# First GPU (after the DDPM job releases it): v2 features (CPU) || embeddings (GPU), then the other half of the
# fine-tune sweep, the classical benchmark / domain shift / realism (CPU), final v2 model, DDPM demo set, figures.
set -uo pipefail
cd ~/cornea-work/sev3
export HF_HUB_OFFLINE=1
P=~/cornea-work/cornea_nucleus/.venv_hpc/bin/python
DEMO=aeaec093b808069a,8807d92dc7962263,29d4f1bd42319a4a,b0deb587911b77cd,12a94083b0d98143
until grep -q harmonisation data/synth_v2/build_info.json 2>/dev/null; do sleep 10; done
echo "start $(date +%T)"
OMP_NUM_THREADS=1 $P scripts/nucleus_sev3_features.py --synth data/synth_v2 --workers 30 > logs/v2_features.log 2>&1 &
FEAT=$!
$P scripts/nucleus_sev3_embed.py --synth data/synth_v2 > logs/v2_embed.log 2>&1 && echo "embed done $(date +%T)"
run() { n=$1; shift; $P scripts/nucleus_sev3_finetune.py --synth data/synth_v2 "$@" > logs/v2_ft_$n.log 2>&1 && echo "OK $n $(date +%T)" || echo "FAILED $n $(date +%T)"; }
run convnext_corn    --arch convnext_tiny --head corn --out results/v2/finetune &
run convnext_corn_s1 --arch convnext_tiny --head corn --cv-seed 1 --out results/v2/finetune &
wait $FEAT; echo "features done $(date +%T)"
( OMP_NUM_THREADS=8 $P scripts/nucleus_sev3_benchmark.py --synth data/synth_v2 --out results/v2/classical > logs/v2_bench.log 2>&1; echo "bench done $(date +%T)"
  OMP_NUM_THREADS=8 $P scripts/nucleus_sev3_domain_shift.py --synth data/synth_v2 --out results/v2/domain_shift.json > logs/v2_domain.log 2>&1; echo "domain done $(date +%T)" ) &
$P scripts/nucleus_sev3_realism.py --datasets data/synth_v1,data/synth_v2 --out results/realism_v2.json > logs/v2_realism.log 2>&1; echo "realism done $(date +%T)"
run final --arch convnext_tiny --head corn --final --exclude-parents $DEMO --out results/v2/final
$P scripts/nucleus_sev3_demo_set.py --parents $DEMO --out data/demo_v2 --ddpm models/ddpm_real > logs/v2_demo.log 2>&1; echo "demo done $(date +%T)"
wait
SEL=$($P - <<'PY'
import json, glob
best = max((json.load(open(f))["fold_mean"]["macro_f1"][0], f) for f in glob.glob("results/v*/finetune/*.json") if "cvseed" not in f)
print(best[1])
PY
)
echo "selected (max mean F1, before tie rule) $SEL"
$P scripts/nucleus_sev3_figures.py --selected "$SEL" > logs/v2_figures.log 2>&1; echo "figures done $(date +%T)"
echo V2A-DONE $(date +%T)
