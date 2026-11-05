#!/usr/bin/env bash
# Stage 03 - classical ML benchmark: 6 feature sets x {LogReg, linear SVM, RBF SVM, RandomForest, ExtraTrees, HistGB, XGBoost}
# (+ ordinal logistic for severity) + majority / magnification-only baselines; 3 x 5 stratified group CV, nested tuning.
STAGE_NAME=03_classical_benchmark
source "$(dirname "$0")/common.sh"
grid=()
if [[ "$(cfg classical.full_grid)" == "true" ]]; then grid=(--full-grid); fi
# shellcheck disable=SC2046
"$PY" scripts/nucleus_benchmark.py --task "$TASK" "${grid[@]}" --jobs "$(cfg classical.jobs)" --seeds $(cfg seeds) --folds "$(cfg outer_folds)" \
  --output-root "$OUT" --no-update-dataset-files
run="$(cat "$OUT/LATEST_nucleus_$TASK.txt")"
[[ -d "$run" ]] || run="$REPO_ROOT/$run"
log "classical run: $run"
test -f "$run/COMPLETE"
