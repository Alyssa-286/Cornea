"""Stage 04: write the frozen DINOv2-small embeddings (originals + training views) as a standalone, checksummed file.

    python hpc/nucleus/scripts/export_embeddings.py --features-manifest runs_hpc/features_manifest_severity.json \
        --out runs_hpc/embeddings

The embeddings are computed in stage 02 (scripts/nucleus_benchmark.py --features-only, GPU if visible) from the pinned
repo-local checkpoint facebook/dinov2-small@ed25f3a31f01 and evaluated in stage 03 with logistic regression, linear SVM
and RBF SVM (feature sets dinov2_small and dinov2_small+handcrafted). This stage only extracts them for reuse/inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--feature-set", default="dinov2_small")
    args = ap.parse_args()
    fm = json.loads(Path(args.features_manifest).read_text(encoding="utf-8"))
    cache = ROOT / fm["cache_file"] if not Path(fm["cache_file"]).is_absolute() else Path(fm["cache_file"])
    if hashlib.sha256(cache.read_bytes()).hexdigest() != fm["cache_sha256"]:
        print("feature cache checksum mismatch"); return 1
    data = np.load(cache, allow_pickle=True)
    fs = args.feature_set
    if f"orig_{fs}" not in data.files:
        print(f"{fs} not in cache"); return 1
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    path = out / f"{fm['task']}_{fs}_embeddings.npz"
    np.savez_compressed(path, image_ids=np.array(fm["image_ids"]), originals=data[f"orig_{fs}"], training_views=data[f"view_{fs}"])
    meta = {"task": fm["task"], "feature_set": fs, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "originals_shape": list(data[f"orig_{fs}"].shape), "training_views_shape": list(data[f"view_{fs}"].shape),
            "encoder": fm["feature_sets"].get(fs), "note": "training_views are augmentations of each original; never use them "
            "for validation. Groups/labels: see the task's fold_assignments.csv."}
    (out / f"{fm['task']}_{fs}_embeddings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
