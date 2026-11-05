#!/usr/bin/env bash
# Stage 01 - verify dataset files (SHA-256), label values and task readiness.
# Exit 0 ready | 2 severity blocked by missing expert labels (dependent jobs will not start) | 1 invalid data.
STAGE_NAME=01_dataset_validation
source "$(dirname "$0")/common.sh"
if [[ -f "$REPO_ROOT/SHA256SUMS.bundle.txt" ]]; then
  log "verifying bundle checksums (SHA256SUMS.bundle.txt)"
  (cd "$REPO_ROOT" && sha256sum --quiet -c SHA256SUMS.bundle.txt) || { log "bundle checksum FAILED - re-transfer"; exit 1; }
  log "bundle checksums OK"
fi
# shellcheck disable=SC2046
"$PY" "$HPC_DIR/scripts/validate_dataset.py" --task "$TASK" --out "$OUT/dataset_validation_$TASK.json" \
  --seeds $(cfg seeds) --folds "$(cfg outer_folds)"
