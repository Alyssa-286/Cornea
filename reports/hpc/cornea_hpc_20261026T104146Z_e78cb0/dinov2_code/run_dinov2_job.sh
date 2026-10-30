#!/usr/bin/env bash
set -uo pipefail
R=/home/gpuuser12/cornea-work/cornea_hpc_20261026T104146Z_e78cb0
P=$R/project_final
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONPATH=$P/src:$R/code_dinov2
echo "job_started_utc=$(date -u +%FT%TZ) host=$(hostname) slurm_job=${SLURM_JOB_ID:-none} cpus=${SLURM_CPUS_PER_TASK:-?}"
"$P/.venv_visual/bin/python" "$R/code_dinov2/run_dinov2_hybrid.py" \
  --project-root "$P" \
  --classical-run "$R/results/pamr_group_pilot_20261026T105659Z_83b5f61b" \
  --checkpoint "$P/checkpoints/dinov2-small-ed25f3a31f01632728cabb09d1542f84ab7b0056" \
  --cache-dir "$R/cache/dinov2_embeddings" \
  --output-dir "$R/results/dinov2_hybrid_20261026_e78cb0" \
  --batch-size 16
rc=$?
echo "job_exit_code=$rc finished_utc=$(date -u +%FT%TZ)"
exit $rc
