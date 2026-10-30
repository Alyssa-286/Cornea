#!/usr/bin/env bash
# Reproduce the OP-116 DINOv2 / hybrid comparison and export on SIT (CPU only).
# Prerequisites (already present in this campaign; re-create only if missing):
#   $P/.venv_visual   python3.12 venv: requirements.txt + torch==2.14.1 (CPU index) + transformers==4.57.1 + safetensors
#   $P/checkpoints/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056   (download_dinov2.sh, pinned revision)
#   $R/results/pamr_group_pilot_20261026T105659Z_83b5f61b                 (completed classical benchmark, run_campaign.sh)
# Re-running writes new output directories; it never overwrites completed results.
set -euo pipefail
R=${R:-/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0}
P=$R/project_final
PY=$P/.venv_visual/bin/python
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=$R/results/dinov2_hybrid_repro_$STAMP
BUNDLE=$R/export/repro_$STAMP/cornea_hpc_pilot_export
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=$P/src:$R/code_dinov2

srun -p gpu-nodes -w sit-gpu -J cornea-dinov2-cpu -c 8 --mem=16G -t 01:00:00 \
  env OMP_NUM_THREADS=8 "$PY" "$R/code_dinov2/run_dinov2_hybrid.py" \
    --project-root "$P" \
    --classical-run "$R/results/pamr_group_pilot_20261026T105659Z_83b5f61b" \
    --checkpoint "$P/checkpoints/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056" \
    --cache-dir "$R/cache/dinov2_embeddings" --output-dir "$OUT" --batch-size 16

srun -p gpu-nodes -w sit-gpu -J cornea-export-cpu -c 4 --mem=8G -t 00:30:00 \
  env OMP_NUM_THREADS=4 "$PY" "$R/code_dinov2/compare_and_export.py" \
    --project-root "$P" \
    --classical-run "$R/results/pamr_group_pilot_20261026T105659Z_83b5f61b" \
    --dinov2-run "$OUT" \
    --checkpoint "$P/checkpoints/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056" \
    --report-dir "$OUT/final_report" --bundle-dir "$BUNDLE" \
    --smoke-images "$R/results/prebenchmark_smoke_cleanenv/images"

# Expected: identical folds; the cached embeddings are reused when the cache key matches;
# model_comparison_all.csv matches the committed one to floating-point precision.
diff <(cut -d, -f1-8 "$OUT/final_report/model_comparison_all.csv") <(cut -d, -f1-8 "$R/final_report/model_comparison_all.csv") && echo "REPRODUCED"
