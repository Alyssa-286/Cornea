#!/usr/bin/env bash
# Stage 09 - export the selected model as a checksummed bundle + zip and run a fresh-process import/inference test.
STAGE_NAME=09_export_model
source "$(dirname "$0")/common.sh"
classical="$(cat "$OUT/LATEST_nucleus_$TASK.txt")"
[[ -d "$classical" ]] || classical="$REPO_ROOT/$classical"
read -r family arch head < <("$PY" "$HPC_DIR/scripts/selection_info.py" "$OUT/comparison/selection.json")
final=()
if [[ "$family" == "deep_learning" ]]; then final=(--final-run "$OUT/nucleus_${TASK}_ft_${arch}__${head}_final"); fi
# version must name the task actually trained: a condition-pilot bundle may never carry a "severity" version string
version="${CORNEA_EXPORT_VERSION:-$(cfg export.version)}"
if [[ "$TASK" != "severity" && "$version" == *severity* ]]; then
  version="nucleus-${TASK}-pilot-2.0.0-hpc"
  log "task=$TASK: export version set to $version (config value names severity)"
fi
if [[ "$TASK" == "severity" && "$version" != *severity* ]]; then
  log "ERROR: severity export with non-severity version '$version'"; exit 1
fi
"$PY" scripts/nucleus_export_final.py --selection "$OUT/comparison/selection.json" --classical "$classical" "${final[@]}" \
  --out "$OUT/export/nucleus_final_export" --version "$version"
(cd "$OUT/export" && sha256sum -c nucleus_final_export.zip.sha256)
