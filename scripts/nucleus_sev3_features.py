"""Handcrafted nuclear morphometrics + rule-based provisional grade for every synthetic and real image.

Features: the seven scale-free indicators of severity_rules (spacing_index, spacing_cv, gap_fraction, area_cv,
irregular_fraction, condensed_fraction, fragment_ratio) plus scale-free density, foreground fraction, area / intensity /
nearest-neighbour quantiles and focus. The rule grade uses the untreated real Control images as reference (as in the
provisional rubric), so it is a zero-training baseline on the synthetic benchmark.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from cornea_ml.nucleus.severity_rules import (  # noqa: E402
    build_reference, dapi_plane, focus_score, grade, measure, segment)


def morph(path: str) -> dict:
    from scipy.spatial import cKDTree
    from skimage.measure import regionprops
    plane = dapi_plane(Path(path))
    seg = segment(plane)
    f = measure(seg, None)
    f["focus_score"] = focus_score(plane)
    props = [p for p in regionprops(seg.labels, intensity_image=plane) if p.area >= 8]
    h, w = plane.shape
    if len(props) >= 3:
        areas = np.array([p.area for p in props], float)
        inten = np.array([p.intensity_mean for p in props], float)
        ecc = np.array([p.eccentricity for p in props], float)
        cents = np.array([p.centroid for p in props], float)
        med_a = float(np.median(areas))
        nn = cKDTree(cents).query(cents, k=2)[0][:, 1]
        f.update({
            "density_scalefree": len(props) * med_a / (h * w),   # ~ fraction of the field 'owned' by nuclei
            "area_q10_rel": float(np.percentile(areas, 10) / med_a),
            "area_q90_rel": float(np.percentile(areas, 90) / med_a),
            "small_fraction": float((areas < 0.35 * med_a).mean()),
            "large_fraction": float((areas > 1.8 * med_a).mean()),
            "inten_cv": float(np.std(inten) / max(np.mean(inten), 1e-6)),
            "inten_q90_rel": float(np.percentile(inten, 90) / max(np.median(inten), 1e-6)),
            "bright_small_fraction": float(((areas < 0.6 * med_a) & (inten > 1.25 * np.median(inten))).mean()),
            "ecc_mean": float(ecc.mean()),
            "nn_q90_rel": float(np.percentile(nn, 90) / max(np.median(nn), 1e-6)),
            "signal_mean": float(plane.mean()), "signal_p99": float(np.percentile(plane, 99)),
        })
    return f


def _job(args):
    key, path = args
    try:
        return key, morph(path)
    except Exception as e:  # keep going; record the failure
        return key, {"error": str(e)[:200]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True, help="synthetic dataset folder (manifest.csv)")
    ap.add_argument("--data-root", default=str(ROOT / "datasets"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    sd = Path(a.synth)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    real = list(csv.DictReader(open(sd / "real_manifest.csv", encoding="utf-8")))
    jobs = [("S|" + r["synth_id"], str(sd / r["path"])) for r in syn] + \
           [("R|" + r["image_id"], str(Path(a.data_root) / r["relative_path"])) for r in real]
    t0 = time.time()
    feats = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (k, f) in enumerate(ex.map(_job, jobs, chunksize=4), 1):
            feats[k] = f
            if i % 100 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    # rule grade: reference = real untreated Controls (leave-one-out for themselves)
    ref_rows = [dict(feats["R|" + r["image_id"]], _id=r["image_id"]) for r in real
                if r["source_condition"] == "Control"]
    for k, f in feats.items():
        if "error" in f or "spacing_index" not in f:
            continue
        rid = k[2:] if k.startswith("R|") else None
        g = grade(f, build_reference(ref_rows, exclude=rid))
        f["rule_points"] = g["damage_points"]
        f["rule_grade"] = g["provisional_grade"]
    (sd / "features.json").write_text(json.dumps(feats))
    bad = [k for k, f in feats.items() if "error" in f or "spacing_index" not in f]
    print(f"done {len(feats)} images, {len(bad)} without features, {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
