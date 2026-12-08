#!/usr/bin/env bash
# Stage 10 - package everything to bring back (run on the login node after the jobs finish). Prints the archive SHA-256.
#   bash hpc/nucleus/scripts/10_collect_outputs.sh
STAGE_NAME=10_collect_outputs
source "$(dirname "$0")/common.sh"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
name="nucleus_hpc_outputs_${TASK}_${stamp}.tar.gz"
rel_out="$(realpath --relative-to="$REPO_ROOT" "$OUT")"
extra=()
[[ -d runs/preflight ]] && extra+=(runs/preflight)
# per-file checksum manifest (resume scratch files *.ckpt.pt / *.tmp are excluded)
find "$rel_out" hpc/nucleus/logs "${extra[@]}" -type f ! -name '*.ckpt.pt' ! -name '*.tmp' ! -name '*.running' \
  ! -name 'OUTPUT_SHA256SUMS.txt' ! -path '*/stages/10_collect_outputs.*' -print0 \
  | sort -z | xargs -0 sha256sum > "$rel_out/OUTPUT_SHA256SUMS.txt"
tar -czf "$name" --exclude='*.ckpt.pt' --exclude='*.tmp' --exclude='*.running' "$rel_out" hpc/nucleus/logs "${extra[@]}"
sha256sum "$name" > "$name.sha256"
log "archive: $REPO_ROOT/$name ($(du -h "$name" | cut -f1))"
cat "$name.sha256"
