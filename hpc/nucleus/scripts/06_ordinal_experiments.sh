#!/usr/bin/env bash
# Stage 06 - ordinal heads (CORAL, CORN) on the configured archs. Severity only; a no-op for the condition task.
# The classical ordinal logistic model (Frank & Hall cumulative decomposition) already runs inside stage 03.
STAGE_NAME=06_ordinal_experiments
STAGE_ID=06
source "$(dirname "$0")/_finetune_stage.sh" "$@"
