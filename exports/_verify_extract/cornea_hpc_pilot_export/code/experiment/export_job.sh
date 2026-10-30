#!/usr/bin/env bash
set -uo pipefail
R=/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0
P=$R/project_final
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 PYTHONWARNINGS="ignore::FutureWarning"
export PYTHONPATH=$P/src:$R/code_dinov2
echo "job_started_utc=$(date -u +%FT%TZ) host=$(hostname) slurm_job=${SLURM_JOB_ID:-none}"
"$P/.venv_visual/bin/python" "$R/code_dinov2/compare_and_export.py" \
  --project-root "$P" \
  --classical-run "$R/results/pamr_group_pilot_20261026T105659Z_83b5f61b" \
  --dinov2-run "$R/results/dinov2_hybrid_20261026_e78cb0" \
  --checkpoint "$P/checkpoints/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056" \
  --report-dir "$R/final_report" \
  --bundle-dir "$R/export/cornea_hpc_pilot_export" \
  --smoke-images "$R/results/prebenchmark_smoke_cleanenv/images"
rc=$?; echo "job_exit_code=$rc"; exit $rc
