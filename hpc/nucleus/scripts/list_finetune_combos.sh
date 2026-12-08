#!/usr/bin/env bash
# Print the fine-tuning combinations "<arch> <head>" of a stage, one per line (line index = Slurm array task id).
#   bash hpc/nucleus/scripts/list_finetune_combos.sh 05     # transfer learning (CE head, all archs)
#   bash hpc/nucleus/scripts/list_finetune_combos.sh 06     # ordinal CORAL/CORN heads (severity only; empty otherwise)
set -euo pipefail
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${CORNEA_PYTHON:-python}"
cfg() { "$PY" "$HPC_DIR/scripts/cfg.py" "$1"; }
case "${1:-}" in
  05) for a in $(cfg finetune.archs); do for h in $(cfg finetune.heads); do echo "$a $h"; done; done ;;
  06) if [[ "$(cfg task)" == "severity" ]]; then
        for a in $(cfg finetune.ordinal_archs); do for h in $(cfg finetune.ordinal_heads); do echo "$a $h"; done; done
      fi ;;
  *) echo "usage: $0 05|06" >&2; exit 1 ;;
esac
