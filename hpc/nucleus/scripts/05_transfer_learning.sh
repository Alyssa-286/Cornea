#!/usr/bin/env bash
# Stage 05 - fine-tune ImageNet CNNs (CE head), one combination per call / array task:
#   bash hpc/nucleus/scripts/05_transfer_learning.sh <index>      (indices: list_finetune_combos.sh 05)
STAGE_NAME=05_transfer_learning
STAGE_ID=05
source "$(dirname "$0")/_finetune_stage.sh" "$@"
