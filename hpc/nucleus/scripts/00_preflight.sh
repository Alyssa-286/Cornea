#!/usr/bin/env bash
# Stage 00 - read-only environment preflight (login node for packages/data; compute node for the GPU part).
# Usage: bash hpc/nucleus/scripts/00_preflight.sh        (exit 0 = OK)
STAGE_NAME=00_preflight
source "$(dirname "$0")/common.sh"
fail=0
log "== base preflight (packages, GPU, Slurm, data, storage) - scripts/hpc/nucleus_preflight.sh"
bash "$REPO_ROOT/scripts/hpc/nucleus_preflight.sh" || fail=1
log "== checkpoint cache (offline, verify only)"
"$PY" "$HPC_DIR/scripts/stage_checkpoints.py" --torch-home "$TORCH_HOME" --verify || fail=1
log "== torch / CUDA functional test"
"$PY" "$HPC_DIR/scripts/cuda_check.py" || fail=1
log "== storage and inputs"
df -h "$REPO_ROOT" | tail -1
for f in hpc/nucleus/config/nucleus_experiment.yaml datasets/Nucleus/manifests/nucleus_image_manifest.csv datasets/Nucleus/annotations/nucleus_labels.csv; do
  if [[ -f "$f" ]]; then log "ok   $f"; else log "MISSING $f"; fail=1; fi
done
"$PY" "$REPO_ROOT/scripts/nucleus_finetune.py" --help >/dev/null || fail=1
if [[ $fail -eq 0 ]]; then log "PREFLIGHT OK"; else log "PREFLIGHT FAILED"; exit 1; fi
