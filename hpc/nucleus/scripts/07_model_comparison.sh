#!/usr/bin/env bash
# Stage 07 - integrity-checked comparison of the classical run and all fine-tuning runs (same task, same dataset/label
# checksums, identical outer folds); selects by mean outer-fold macro-F1. ALLOW_PARTIAL=1 skips unfinished fine-tune runs.
STAGE_NAME=07_model_comparison
source "$(dirname "$0")/common.sh"
classical="$(cat "$OUT/LATEST_nucleus_$TASK.txt")"
[[ -d "$classical" ]] || classical="$REPO_ROOT/$classical"
ft=()
for d in "$OUT"/nucleus_"$TASK"_ft_*_cv; do [[ -d "$d" ]] && ft+=("$d"); done
log "classical: $classical | fine-tune runs: ${#ft[@]}"
partial=()
if [[ "${ALLOW_PARTIAL:-0}" == "1" ]]; then partial=(--allow-partial); fi
"$PY" scripts/nucleus_compare.py --task "$TASK" --classical "$classical" --finetune "${ft[@]}" --out "$OUT/comparison" "${partial[@]}"
cat "$OUT/comparison/comparison.md"
