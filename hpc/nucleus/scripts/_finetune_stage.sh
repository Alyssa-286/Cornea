#!/usr/bin/env bash
# Shared body of stages 05/06: run ONE fine-tuning CV, chosen by SLURM_ARRAY_TASK_ID or the first argument.
# Fixed run names make a requeued / re-submitted task resume from its completed folds and last epoch checkpoint.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
idx="${1:-${SLURM_ARRAY_TASK_ID:-0}}"
mapfile -t combos < <(bash "$HPC_DIR/scripts/list_finetune_combos.sh" "$STAGE_ID")
if [[ ${#combos[@]} -eq 0 ]]; then log "no combinations for stage $STAGE_ID with task=$TASK (nothing to do)"; exit 0; fi
if (( idx >= ${#combos[@]} )); then log "array index $idx >= ${#combos[@]} combinations"; exit 1; fi
read -r arch head <<< "${combos[$idx]}"
log "combination $idx of ${#combos[@]}: $arch / $head"
# shellcheck disable=SC2046
"$PY" scripts/nucleus_finetune.py --task "$TASK" --arch "$arch" --head "$head" \
  --epochs "$(cfg finetune.epochs)" --batch-size "$(cfg finetune.batch_size)" --image-size "$(cfg finetune.image_size)" \
  --seeds $(cfg seeds) --folds "$(cfg outer_folds)" --output-root "$OUT" --run-name "nucleus_${TASK}_ft_${arch}__${head}_cv"
test -f "$OUT/nucleus_${TASK}_ft_${arch}__${head}_cv/COMPLETE"
