#!/usr/bin/env bash
# Non-destructive preflight for the Nucleus pipeline. Read-only checks; writes one report under runs/preflight/.
#   bash scripts/hpc/nucleus_preflight.sh
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${CORNEA_OUTPUT_ROOT:-$REPO_ROOT/runs}/preflight"
mkdir -p "$OUT_DIR"
REPORT="$OUT_DIR/nucleus_preflight_$(date -u +%Y%m%dT%H%M%SZ).txt"
ok=1
{
  echo "== host";            hostname; date -u
  echo "== repo";            echo "$REPO_ROOT"; (cd "$REPO_ROOT" && git rev-parse --short HEAD 2>/dev/null || echo "no git metadata (bundle copy)")
  echo "== python";          command -v python || echo "python not on PATH"; python --version 2>&1
  echo "== packages";        python -c "import numpy, sklearn, scipy, PIL, torch, torchvision, transformers, xgboost; print('numpy', numpy.__version__, '| sklearn', sklearn.__version__, '| torch', torch.__version__, '| torchvision', torchvision.__version__, '| transformers', transformers.__version__, '| xgboost', xgboost.__version__); print('cuda visible:', torch.cuda.is_available())" 2>&1 || ok=0
  echo "== GPU (only meaningful on a compute node)"; (command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv) || echo "nvidia-smi not available here"
  echo "== slurm";           (command -v sinfo >/dev/null && sinfo -s) || echo "sinfo unavailable"
  echo "== my jobs";         (command -v squeue >/dev/null && squeue -u "${CORNEA_SLURM_USER:-$USER}") || echo "squeue unavailable"
  echo "== dataset"
  for f in datasets/Nucleus/manifests/nucleus_image_manifest.csv datasets/Nucleus/deekshaakka datasets/Nucleus/Control/40x datasets/Nucleus/MET; do
    if [[ -e "$REPO_ROOT/$f" ]]; then echo "ok   $f"; else echo "MISSING $f"; ok=0; fi
  done
  echo "images: $(find "$REPO_ROOT/datasets/Nucleus" -type f \( -iname '*.jpg' -o -iname '*.png' -o -iname '*.tif' \) -not -path '*/augmented/*' | wc -l)"
  echo "== checkpoints"
  ck="$REPO_ROOT/exports/_verify_extract/cornea_hpc_pilot_export/checkpoint/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors"
  if [[ -f "$ck" ]]; then echo "ok   DINOv2-small $(sha256sum "$ck" | cut -c1-16)"; else echo "MISSING DINOv2-small checkpoint"; ok=0; fi
  for w in resnet18-f37072fd.pth efficientnet_b0_rwightman-7f5810bc.pth mobilenet_v3_large-5c1a4163.pth; do
    if [[ -f "${TORCH_HOME:-$REPO_ROOT/hpc_cache/torch}/hub/checkpoints/$w" ]]; then echo "ok   $w"; else echo "MISSING $w (compute nodes may be offline)"; ok=0; fi
  done
  echo "== storage";         df -h "$REPO_ROOT" | tail -1
  echo "== verdict";         if [[ $ok -eq 1 ]]; then echo "PREFLIGHT OK"; else echo "PREFLIGHT FAILED - fix the items above before submitting"; fi
} 2>&1 | tee "$REPORT"
echo "report: $REPORT"
[[ $ok -eq 1 ]]
