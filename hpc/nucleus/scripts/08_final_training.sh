#!/usr/bin/env bash
# Stage 08 - final model on all labelled originals.
#   classical winner  -> already fitted on all originals by stage 03 (selected_pipeline.pkl); nothing to train
#   fine-tuned winner -> retrain for the median CV best epoch (no validation data influences this fit)
STAGE_NAME=08_final_training
source "$(dirname "$0")/common.sh"
read -r family arch head < <("$PY" "$HPC_DIR/scripts/selection_info.py" "$OUT/comparison/selection.json")
log "selected: $family $arch $head"
if [[ "$family" == "deep_learning" ]]; then
  "$PY" scripts/nucleus_finetune.py --task "$TASK" --arch "$arch" --head "$head" --final \
    --from-cv "$OUT/nucleus_${TASK}_ft_${arch}__${head}_cv" --image-size "$(cfg finetune.image_size)" \
    --batch-size "$(cfg finetune.batch_size)" --output-root "$OUT" --run-name "nucleus_${TASK}_ft_${arch}__${head}_final"
  test -f "$OUT/nucleus_${TASK}_ft_${arch}__${head}_final/model_final.pt"
else
  log "classical model selected: its final pipeline was fitted on all originals in stage 03 - nothing to train"
fi
