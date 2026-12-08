"""Build the synthetic four-class Nucleus severity benchmark (Control / Mild / Moderate / Severe).

Parents: every real, gradable, standard-export Nucleus image (reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv,
insufficient_evidence == False). For each parent and class, K variants are synthesised by
src/cornea_ml/nucleus/synth.py (mechanism-based damage; null-damage resynthesis for Control) followed by the same
acquisition jitter for every class, saved as JPEG (quality matched to the originals).

Outputs (under --out):
  images/<class>/<parent_id>__<class>__k<k>.jpg
  manifest.csv          one row per synthetic image: parent, leakage group, class, ordinal label, damage parameters
  real_manifest.csv     the untouched real parents (used only as a real-image specificity check, never for training)
  build_info.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus.severity_rules import segment  # noqa: E402
from cornea_ml.nucleus.synth import CLASSES, SYNTH_VERSION, LEVELS, acquisition_jitter, sample_params, synthesize  # noqa: E402


def _seed(*parts: object) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def _work(args: tuple) -> list[dict]:
    row, data_root, out, k_per_class, base_seed = args
    src = Path(data_root) / row["relative_path"]
    img = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255.0
    labels = segment(img[..., 2]).labels
    recs = []
    for ci, cls in enumerate(CLASSES):
        for k in range(k_per_class):
            rng = np.random.default_rng(_seed(base_seed, row["image_id"], cls, k))
            params = sample_params(cls, rng)
            syn, rec = synthesize(img, params, rng, labels=labels)
            syn = acquisition_jitter(syn, rng)
            rel = Path("images") / cls / f"{row['image_id']}__{cls}__k{k}.jpg"
            dst = Path(out) / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray((syn * 255 + 0.5).astype(np.uint8)).save(dst, quality=92)
            recs.append({
                "synth_id": f"{row['image_id']}__{cls}__k{k}", "path": rel.as_posix(), "parent_id": row["image_id"],
                "leakage_group": row["leakage_group"], "source_condition": row["source_condition"],
                "magnification": row["magnification"], "label": cls, "label_ordinal": ci, "variant": k,
                "nuclei_parent": rec.get("nuclei"), "fates": json.dumps(rec.get("fates", {})),
                "params": json.dumps(rec["params"]),
            })
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grades", default=str(ROOT / "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv"))
    ap.add_argument("--data-root", default=str(ROOT / "datasets"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=4, help="variants per parent and class")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.grades, encoding="utf-8")) if r["insufficient_evidence"] == "False"]
    if a.limit:
        rows = rows[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs: list[dict] = []
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_work, (r, a.data_root, str(out), a.k, a.seed)) for r in rows]
        for i, f in enumerate(as_completed(futs), 1):
            recs.extend(f.result())
            if i % 10 == 0 or i == len(futs):
                print(f"{i}/{len(futs)} parents  {time.time() - t0:.0f}s", flush=True)
    recs.sort(key=lambda r: r["synth_id"])
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    with open(out / "real_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["image_id", "relative_path", "leakage_group", "source_condition", "magnification", "provisional_grade"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    info = {"synth_version": SYNTH_VERSION, "parents": len(rows), "k_per_class": a.k, "images": len(recs),
            "seed": a.seed, "levels": LEVELS, "seconds": round(time.time() - t0, 1)}
    (out / "build_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "levels"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
