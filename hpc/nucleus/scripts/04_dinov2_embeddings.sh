#!/usr/bin/env bash
# Stage 04 - export the frozen DINOv2-small embeddings computed in stage 02 as a standalone checksummed file.
# (LogReg / linear SVM / RBF SVM probes on these embeddings are part of stage 03: feature sets dinov2_small[+handcrafted].)
STAGE_NAME=04_dinov2_embeddings
source "$(dirname "$0")/common.sh"
"$PY" "$HPC_DIR/scripts/export_embeddings.py" --features-manifest "$OUT/features_manifest_$TASK.json" --out "$OUT/embeddings"
