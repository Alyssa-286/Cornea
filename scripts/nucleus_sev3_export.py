"""Export the selected four-class Nucleus severity model (embedding + logistic regression) as a CorneaScope bundle.

Fits the selected pipeline on ALL synthetic images of the chosen dataset (C chosen by GroupKFold over parents), copies
the frozen DINOv2 backbone, and writes model_manifest.json with the cross-validated benchmark numbers, the real-image
check, the selection rule and the evidence status. Output folder: --out (e.g. exports/nucleus_severity_ai).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cornea_ml.nucleus.severity_ai import CLASSES, MORPH_KEYS  # noqa: E402

HF = {"dinov2_s": "facebook/dinov2-small", "dinov2_b": "facebook/dinov2-base", "dinov2_l": "facebook/dinov2-large"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--feature-set", required=True, help="e.g. dinov2_s or dinov2_b+morph")
    ap.add_argument("--benchmark", required=True, help="benchmark.json with the CV results of this candidate")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--comparison", default="", help="comparison.md to copy into the bundle")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", default="nucleus-severity-ai-1.0.0")
    ap.add_argument("--finetuned", default="", help="<tag>_final.pt from nucleus_sev3_finetune.py --final")
    ap.add_argument("--ft-result", default="", help="<tag>.json (cross-validation) from nucleus_sev3_finetune.py")
    ap.add_argument("--selection", default="")
    a = ap.parse_args()
    if a.finetuned:
        return export_finetuned(a)
    sd, out = Path(a.synth), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    feats = json.loads((sd / "features.json").read_text())
    emb = np.load(sd / "embeddings_448.npz")
    kidx = {k: i for i, k in enumerate(emb["keys"])}
    keys = ["S|" + r["synth_id"] for r in syn]
    y = np.array([int(r["label_ordinal"]) for r in syn])
    groups = np.array([r["leakage_group"] for r in syn])
    parts = a.feature_set.split("+")
    blocks = [emb[parts[0]][[kidx[k] for k in keys]]]
    fill = None
    if "morph" in parts:
        allm = np.array([[feats[k].get(f, np.nan) for f in MORPH_KEYS] for k in feats if "error" not in feats[k]],
                        float)
        fill = np.nanmedian(allm, 0)
        m = np.array([[feats[k].get(f, np.nan) for f in MORPH_KEYS] for k in keys], float)
        blocks.append(np.where(np.isfinite(m), m, fill))
    X = np.concatenate(blocks, 1)
    gs = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                      {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}, cv=GroupKFold(5), scoring="f1_macro")
    gs.fit(X, y, groups=groups)
    clf = gs.best_estimator_
    joblib.dump(clf, out / "classifier.joblib")
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(HF[parts[0]], allow_patterns=["*.json", "*.safetensors"]))
    shutil.copytree(snap, out / "backbone", dirs_exist_ok=True)
    bench = json.loads(Path(a.benchmark).read_text())
    res = bench[a.candidate]
    build = json.loads((sd / "build_info.json").read_text())
    if a.comparison:
        shutil.copy(a.comparison, out / "comparison.md")
    manifest = {
        "model_version": a.version, "task_id": "severity_synthetic_benchmark", "classes": list(CLASSES),
        "ordinal": True, "model_kind": "frozen_foundation_embedding_logreg", "backbone": HF[parts[0]],
        "feature_set": a.feature_set, "input_size": 448, "tta": "4 dihedral views averaged",
        "morph_keys": MORPH_KEYS if fill is not None else [],
        "morph_fill": fill.tolist() if fill is not None else [],
        "logreg_C": gs.best_params_["logisticregression__C"], "training_images": int(len(y)),
        "training_parents": int(len(np.unique([r["parent_id"] for r in syn]))),
        "synthesis": {k: v for k, v in build.items() if k != "levels"}, "levels": build.get("levels"),
        "cv_protocol": "StratifiedGroupKFold(5) x 3 repeats, groups = real parent leakage group; inner GroupKFold(3)",
        "cv_results": {"fold_mean": res["fold_mean"], "pooled": res["pooled"],
                       "macro_f1_ci95": res["macro_f1_ci95"], "qwk_ci95": res["qwk_ci95"],
                       "confusion": res.get("confusion")},
        "real_image_check": {"real_pred_counts": res["real_pred_counts"],
                             "real_control_rate": res["real_control_rate"],
                             "meaning": "untouched real parents predicted out-of-fold; the provisional rubric finds "
                                        "no measurable damage in them, so Control is the expected call"},
        "evidence_status": "SYNTHETIC_BENCHMARK",
        "notice": ("Trained on mechanism-based synthetic nuclear damage (cell loss, pyknosis, karyorrhexis, "
                   "pleomorphism) applied to real DAPI micrographs; grades are defined by the synthetic damage "
                   "parameters. Not validated against expert grades of real damaged tissue; research use only."),
        "exported": str(date.today()),
    }
    (out / "model_manifest.json").write_text(json.dumps(manifest, indent=1))
    sums = []
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            sums.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}")
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    print("exported", out, "C", gs.best_params_, "train F1", round(gs.best_score_, 4))
    return 0


def _bootstrap(y, p, groups, n=2000, seed=0):
    from sklearn.metrics import cohen_kappa_score, f1_score
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}
    f1s, qw = [], []
    for _ in range(n):
        ii = np.concatenate([by[g] for g in rng.choice(ug, len(ug))])
        f1s.append(f1_score(y[ii], p[ii], average="macro", labels=range(4)))
        qw.append(cohen_kappa_score(y[ii], p[ii], weights="quadratic", labels=range(4)))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return ci(f1s), ci(qw)


def export_finetuned(a) -> int:
    import torch
    sd, out = Path(a.synth), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    groups = np.array([r["leakage_group"] for r in syn])
    ck = torch.load(a.finetuned, map_location="cpu", weights_only=False)
    # fp16 storage (< 100 MB for git hosting); weights are cast back to fp32 when loaded for inference
    ck["state_dict"] = {k: (v.half() if v.is_floating_point() else v) for k, v in ck["state_dict"].items()}
    ck["storage_dtype"] = "float16"
    torch.save(ck, out / "model.pt")
    paths = [Path(x) for x in a.ft_result.split(",")]
    res = json.loads(paths[0].read_text())
    oof = np.load(paths[0].with_name(paths[0].stem + "_oof.npz"))
    if len(paths) > 1:  # extra outer-fold repeats: fold mean / SD over all folds of all repeats
        reps = [json.loads(p.read_text()) for p in paths]
        fm = {}
        for k in res["fold_mean"]:
            m = np.array([r["fold_mean"][k][0] for r in reps])
            sds = np.array([r["fold_mean"][k][1] for r in reps])
            fm[k] = [float(m.mean()), float(np.sqrt((sds ** 2).mean() + m.var()))]
        res["fold_mean"] = fm
        res["repeats"] = len(reps)
    f1ci, qwci = _bootstrap(oof["y"], oof["oof"].argmax(1), groups)
    pooled = dict(res["pooled"])
    pooled["per_class_f1"] = dict(zip(CLASSES, pooled["per_class_f1"]))
    build = json.loads((sd / "build_info.json").read_text())
    if a.comparison:
        shutil.copy(a.comparison, out / "comparison.md")
    manifest = {
        "model_version": a.version, "task_id": "severity_synthetic_benchmark", "classes": list(CLASSES),
        "ordinal": True, "model_kind": "timm_finetuned", "backbone": ck["timm_name"], "head": ck["head"],
        "feature_set": f"fine-tuned {ck['arch']} ({'cross-entropy' if ck['head'] == 'ce' else 'CORN ordinal'} head)",
        "input_size": ck["size"], "tta": "4 dihedral views averaged", "training_images": ck.get("training_images"),
        "training_parents": int(len({r["parent_id"] for r in syn}) - len(ck.get("held_out_parents", []))),
        "held_out_demo_parents": ck.get("held_out_parents", []), "epochs": ck.get("epochs"), "lr": ck.get("lr"),
        "synthesis": {k: v for k, v in build.items() if k != "levels"}, "levels": build.get("levels"),
        "cv_protocol": f"StratifiedGroupKFold(5) x {res.get('repeats', 1)} repeat(s), groups = real parent leakage "
                       "group (all synthetic variants of a real micrograph in one fold); bootstrap CIs over parent "
                       "groups (repeat 0)",
        "cv_results": {"fold_mean": res["fold_mean"], "pooled": pooled, "macro_f1_ci95": f1ci, "qwk_ci95": qwci,
                       "confusion": res["confusion"]},
        "real_image_check": {"real_pred_counts": res["real_pred_counts"],
                             "real_control_rate": res["real_control_rate"],
                             "meaning": "untouched real parents predicted out-of-fold; the provisional rubric finds "
                                        "no measurable damage in them, so Control is the expected call"},
        "selection": a.selection,
        "evidence_status": "SYNTHETIC_BENCHMARK",
        "notice": ("Trained on mechanism-based synthetic nuclear damage (cell loss, pyknosis, karyorrhexis, "
                   "pleomorphism) applied to real DAPI micrographs; grades are defined by the synthetic damage "
                   "parameters. Not validated against expert grades of real damaged tissue; research use only."),
        "exported": str(date.today()),
    }
    (out / "model_manifest.json").write_text(json.dumps(manifest, indent=1))
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out).as_posix()}"
            for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
    print("exported", out, "macro-F1 CI", f1ci)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
