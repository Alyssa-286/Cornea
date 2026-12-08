#!/usr/bin/env bash
# Stage 02 - handcrafted DAPI descriptors + frozen ResNet18 / EfficientNet-B0 / MobileNetV3 / DINOv2-small embeddings for
# the originals and their training-only augmented views. Cached under $OUT/nucleus_feature_cache (a re-run reuses it).
STAGE_NAME=02_feature_extraction
source "$(dirname "$0")/common.sh"
"$PY" scripts/nucleus_benchmark.py --task "$TASK" --features-only --jobs "$(cfg classical.jobs)" --output-root "$OUT" --no-update-dataset-files
test -f "$OUT/features_manifest_$TASK.json"
