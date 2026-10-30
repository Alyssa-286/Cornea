#!/usr/bin/env python3
"""Verify pinned DINOv2-small, extract cached CPU embeddings, and run DINOv2-only / hybrid
candidates on the exact grouped outer folds of the completed classical benchmark.

Usage (on sit-gpu, CPU only):
  python run_dinov2_hybrid.py --project-root P --classical-run C --checkpoint K \
      --cache-dir D --output-dir O [--threads N] [--batch-size 16]
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--classical-run", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    project = Path(args.project_root).resolve()
    sys.path.insert(0, str(project / "src"))
    from cornea_ml.data import iter_archive_images, open_image_record, validate_group_pilot_records
    from cornea_ml.evaluate import run_nested_cv, stratified_group_folds
    import cornea_embed_models as cem

    classical = Path(args.classical_run).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    status = {"started_utc": now(), "host": socket.getfqdn(), "python": sys.version, "platform": platform.platform(),
              "threads": args.threads, "batch_size": args.batch_size, "cuda_required": False, "stages": {}}
    versions = {d: importlib.metadata.version(d) for d in ("numpy", "scikit-learn", "torch", "transformers", "safetensors", "Pillow")}
    status["versions"] = versions
    import torch
    status["torch_cuda_available"] = bool(torch.cuda.is_available())
    status["device_used"] = "cpu"

    # ---- 1. checkpoint verification
    report = cem.verify_checkpoint(Path(args.checkpoint))
    dump(out / "checkpoint_verification.json", report)
    status["stages"]["checkpoint_verification"] = "passed"

    # ---- 2. eligible rows, aligned with the classical benchmark
    archive = project / "drive-download-20261026T090122Z-1-001.zip"
    records, unsafe, _ = iter_archive_images(archive)
    if unsafe:
        raise RuntimeError(f"unsafe archive members: {unsafe[:3]}")
    eligible, counts, issues = validate_group_pilot_records(records)
    if issues:
        raise RuntimeError("; ".join(issues))
    # duplicate groups come from the audited manifest exactly as in the classical run
    with (classical / "training_manifest.csv").open(newline="", encoding="utf-8-sig") as handle:
        manifest = list(csv.DictReader(handle))
    with np.load(classical / "features.npz", allow_pickle=False) as cached:
        x_hand = cached["x"].astype(float)
        y = cached["y"].astype(str)
        groups = cached["groups"].astype(str)
        sample_ids = cached["sample_ids"].astype(str).tolist()
        hand_names = cached["feature_names"].astype(str).tolist()
    by_id = {row["image_id"]: row for row in eligible}
    if [r["image_id"] for r in manifest] != sample_ids or set(by_id) != set(sample_ids):
        raise RuntimeError("Eligible rows do not match the classical benchmark feature cache")
    for row in manifest:
        rec = by_id[row["image_id"]]
        if rec["sha256"] != row["sha256"] or rec["source_group"] != row["target"]:
            raise RuntimeError(f"Archive record differs from classical manifest: {row['image_id']}")
    ordered = [by_id[s] for s in sample_ids]
    status["sample_count"] = len(sample_ids)
    status["class_counts"] = {c: int((y == c).sum()) for c in sorted(set(y))}
    status["duplicate_group_count"] = int(len(set(groups)))

    # identical outer folds
    with (classical / "split_assignments.csv").open(newline="", encoding="utf-8-sig") as handle:
        saved_split = {r["sample_id"]: int(r["outer_test_fold"]) for r in csv.DictReader(handle)}
    folds = stratified_group_folds(y, groups, 5, args.seed)
    rebuilt = {sample_ids[i]: k + 1 for k, (_, test) in enumerate(folds) for i in test}
    if rebuilt != saved_split:
        raise RuntimeError("Re-derived outer folds differ from the classical split_assignments.csv")
    for k, (train, test) in enumerate(folds):
        if set(groups[train]) & set(groups[test]):
            raise RuntimeError(f"duplicate group leakage in fold {k + 1}")
    status["stages"]["outer_folds_identical_to_classical"] = "passed"

    # ---- 3. cached embedding extraction
    key, key_payload = cem.embedding_cache_key(report["files"], [(r["image_id"], r["sha256"]) for r in ordered], versions["torch"], versions["transformers"])
    cache_file = cache_dir / f"dinov2_small_{cem.REVISION[:12]}_{key[:16]}.npz"
    dump(out / "embedding_cache_key.json", {"cache_key_sha256": key, "cache_file": str(cache_file), "key_payload": key_payload})
    errors: list[dict[str, str]] = []
    if cache_file.exists():
        with np.load(cache_file, allow_pickle=False) as cached:
            if str(cached["cache_key"]) != key or cached["sample_ids"].astype(str).tolist() != sample_ids:
                raise RuntimeError("Embedding cache file does not match its key")
            emb = cached["embeddings"].astype(np.float32)
        status["stages"]["embedding_extraction"] = "reused cache"
    else:
        t0 = time.time()
        embedder = cem.DinoV2Embedder(args.checkpoint, threads=args.threads)
        emb = np.full((len(ordered), 768), np.nan, dtype=np.float32)
        for start in range(0, len(ordered), args.batch_size):
            batch = ordered[start:start + args.batch_size]
            images, positions = [], []
            for offset, rec in enumerate(batch):
                try:
                    images.append(open_image_record(archive, rec))
                    positions.append(start + offset)
                except Exception as exc:
                    errors.append({"image_id": rec["image_id"], "relative_path": rec["relative_path"], "stage": "decode", "error": f"{type(exc).__name__}: {exc}"})
            if not images:
                continue
            try:
                emb[positions] = embedder.embed(images)
            except Exception as exc:
                for pos in positions:
                    errors.append({"image_id": ordered[pos]["image_id"], "relative_path": ordered[pos]["relative_path"], "stage": "forward", "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{now()}] embedded {min(start + args.batch_size, len(ordered))}/{len(ordered)}", flush=True)
        # determinism re-check on the first batch
        first = ordered[:min(args.batch_size, len(ordered))]
        again = embedder.embed([open_image_record(archive, r) for r in first])
        repeat_diff = float(np.max(np.abs(again - emb[:len(first)])))
        seconds = time.time() - t0
        finite_rows = int(np.isfinite(emb).all(axis=1).sum())
        if errors or finite_rows != len(ordered):
            with (out / "extraction_errors.csv").open("w", newline="", encoding="utf-8") as handle:
                w = csv.DictWriter(handle, fieldnames=["image_id", "relative_path", "stage", "error"])
                w.writeheader(); w.writerows(errors)
            raise RuntimeError(f"Embedding extraction incomplete: {len(errors)} errors, {finite_rows}/{len(ordered)} finite rows")
        tmp = cache_file.with_name(cache_file.stem + ".tmp.npz")
        np.savez_compressed(tmp, embeddings=emb, sample_ids=np.asarray(sample_ids), image_sha256=np.asarray([r["sha256"] for r in ordered]), cache_key=np.asarray(key))
        tmp.replace(cache_file)
        status["stages"]["embedding_extraction"] = "extracted"
        status["extraction"] = {"seconds": round(seconds, 2), "images": len(ordered), "finite_rows": finite_rows,
                                "repeat_first_batch_max_abs_diff": repeat_diff, "embedding_dim": int(emb.shape[1])}
    with (out / "extraction_errors.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=["image_id", "relative_path", "stage", "error"])
        w.writeheader(); w.writerows(errors)
    status["extraction_error_count"] = len(errors)
    status["embedding_cache_file"] = str(cache_file)
    status["embedding_cache_sha256"] = cem.sha256_file(cache_file)
    dump(out / "status.json", status)

    # ---- 4. nested grouped CV on the same folds
    group_index = {g: i for i, g in enumerate(sorted(set(groups)))}
    group_code = np.array([group_index[g] for g in groups], dtype=float)[:, None]
    x = np.concatenate([group_code, x_hand, emb.astype(float)], axis=1)
    specs = cem.candidate_specs(n_hand=x_hand.shape[1])
    bench = out / "benchmark"
    resume = (bench / "progress.json").exists()
    meta = {"feature_layout": {"column_0": "duplicate-group integer code (grouped internal folds only; not a feature)",
                               "handcrafted_columns": [1, 1 + x_hand.shape[1]], "dinov2_columns": [1 + x_hand.shape[1], x.shape[1]]},
            "feature_names": ["__group_code__"] + hand_names + [f"dinov2_cls_{i}" for i in range(384)] + [f"dinov2_patchmean_{i}" for i in range(384)],
            "embedding_cache_key": key, "checkpoint": {"model_id": cem.MODEL_ID, "revision": cem.REVISION, "safetensors_sha256": report["files"]["model.safetensors"]["sha256"]},
            "pooling": cem.POOLING, "processor": cem.PROCESSOR_POLICY, "classical_run": str(classical),
            "training_hardware": "SIT compute node sit-gpu; CPU only (NVIDIA driver/library mismatch, CUDA unusable)", "versions": versions}
    t0 = time.time()
    result = run_nested_cv(x, y, groups, specs, bench, sample_ids=sample_ids, requested_splits=5, requested_inner_splits=3,
                           seed=args.seed, resume=resume, run_metadata=meta,
                           task_name="PAMR experimental source-group classification (h7/hm7/m7) - DINOv2 and hybrid candidates",
                           target_definition="source folder category h7, hm7, or m7; not four-class severity")
    # run_nested_cv's default limitation text says no embedding was used; correct it for this run.
    metrics = json.loads((bench / "metrics.json").read_text(encoding="utf-8"))
    metrics["limitations"] = [
        "This exploratory task predicts experimental source group (h7/hm7/m7) only and is not severity grading.",
        "Images from the same animal/cornea/field could not be grouped because those IDs were not supplied; folds group only detected duplicate clusters.",
        f"Frozen {cem.MODEL_ID}@{cem.REVISION} embeddings ({cem.POOLING}); backbone not fine-tuned.",
        "OOF CV estimates are exploratory; no independent test set or biological grouping metadata was supplied.",
    ]
    dump(bench / "metrics.json", metrics)
    manifest_json = json.loads((bench / "model_manifest.json").read_text(encoding="utf-8"))
    manifest_json["checkpoint_provenance"] = meta["checkpoint"] | {"license": "Apache-2.0 per model card", "pooling": cem.POOLING, "processor": cem.PROCESSOR_POLICY}
    manifest_json["feature_layout"] = meta["feature_layout"]
    dump(bench / "model_manifest.json", manifest_json)
    status["stages"]["nested_cv"] = "passed"
    status["nested_cv_seconds"] = round(time.time() - t0, 2)
    status["benchmark_selected_within_new_candidates"] = result["selected_model"]
    status["finished_utc"] = now()
    dump(out / "status.json", status)
    print(json.dumps({"status": "passed", "comparison": result["comparison"]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
