#!/usr/bin/env bash
# Stage 09 - export the selected model as a checksummed bundle + zip and run a fresh-process import/inference test.
STAGE_NAME=09_export_model
source "$(dirname "$0")/common.sh"
classical="$(cat "$OUT/LATEST_nucleus_$TASK.txt")"
[[ -d "$classical" ]] || classical="$REPO_ROOT/$classical"
read -r family arch head < <("$PY" "$HPC_DIR/scripts/selection_info.py" "$OUT/comparison/selection.json")
final=()
if [[ "$family" == "deep_learning" ]]; then final=(--final-run "$OUT/nucleus_${TASK}_ft_${arch}__${head}_final"); fi
"$PY" scripts/nucleus_export_final.py --selection "$OUT/comparison/selection.json" --classical "$classical" "${final[@]}" \
  --out "$OUT/export/nucleus_final_export" --version "$(cfg export.version)"
(cd "$OUT/export" && sha256sum -c nucleus_final_export.zip.sha256)
