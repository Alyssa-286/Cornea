"""Four-class (Control / Mild / Moderate / Severe) benchmark on the synthetic Nucleus severity dataset.

Evaluation: StratifiedGroupKFold(5) x 3 repeats. Groups = the real parent's leakage group, so every synthetic variant
of a real image (and its duplicates) is in the same fold: a model is always tested on damage synthesised on real
micrographs it has never seen. Hyper-parameters by inner GroupKFold(3). Metrics: accuracy, macro-F1, balanced accuracy,
quadratic weighted kappa (ordinal agreement), MAE in grades, per-class F1; group bootstrap 95 % CIs.

Real-image check: each untouched real parent is predicted by the outer-fold model that did not see it. Because the
real images show no measurable damage (provisional rubric: 72/77 CONTROL), a sound model should call most of them
Control; a model that has learnt "synthetic vs real" artefacts would not.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
CLASSES = ["Control", "Mild", "Moderate", "Severe"]
RULE_MAP = {"CONTROL": 0, "MILD": 1, "MODERATE": 2, "SEVERE": 3}
MORPH_KEYS = ["spacing_index", "spacing_cv", "gap_fraction", "area_cv", "irregular_fraction", "condensed_fraction",
              "fragment_ratio", "foreground_fraction", "focus_score", "density_scalefree", "area_q10_rel",
              "area_q90_rel", "small_fraction", "large_fraction", "inten_cv", "inten_q90_rel", "bright_small_fraction",
              "ecc_mean", "nn_q90_rel"]


def metrics(y, p) -> dict:
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=range(4)),
            "balanced_accuracy": balanced_accuracy_score(y, p),
            "qwk": cohen_kappa_score(y, p, weights="quadratic", labels=range(4)),
            "mae_grades": float(np.mean(np.abs(np.asarray(y) - np.asarray(p)))),
            "per_class_f1": dict(zip(CLASSES, f1_score(y, p, average=None, labels=range(4)).round(4).tolist()))}


def bootstrap(y, p, groups, n=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    f1s, qw, acc = [], [], []
    for _ in range(n):
        gs = rng.choice(ug, len(ug))
        ii = np.concatenate([idx_by[g] for g in gs])
        f1s.append(f1_score(y[ii], p[ii], average="macro", labels=range(4)))
        qw.append(cohen_kappa_score(y[ii], p[ii], weights="quadratic", labels=range(4)))
        acc.append(accuracy_score(y[ii], p[ii]))
    ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"macro_f1_ci95": ci(f1s), "qwk_ci95": ci(qw), "accuracy_ci95": ci(acc)}


class OrdinalLR:
    """Frank & Hall (2001) ordinal decomposition: K-1 binary 'grade > k' logistic models."""

    def __init__(self, C=1.0):
        self.C = C

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        self.ms = [LogisticRegression(C=self.C, max_iter=3000).fit(Xs, (y > k).astype(int)) for k in range(3)]
        return self

    def predict_proba(self, X):
        Xs = self.sc.transform(X)
        g = np.column_stack([m.predict_proba(Xs)[:, 1] for m in self.ms])
        g = np.minimum.accumulate(g, axis=1)
        p = np.column_stack([1 - g[:, 0], g[:, 0] - g[:, 1], g[:, 1] - g[:, 2], g[:, 2]])
        return np.clip(p, 0, 1) / np.clip(p, 0, 1).sum(1, keepdims=True)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def lr_grid():
    return GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000)),
                        {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}, cv=GroupKFold(3), scoring="f1_macro",
                        n_jobs=1)


def candidates():
    return {
        "morph_logreg": ("morph", lr_grid),
        "morph_ordinal_logreg": ("morph", lambda: OrdinalLR(C=1.0)),
        "morph_random_forest": ("morph", lambda: RandomForestClassifier(500, min_samples_leaf=2, n_jobs=8,
                                                                         random_state=0)),
        "morph_extra_trees": ("morph", lambda: ExtraTreesClassifier(500, min_samples_leaf=2, n_jobs=8,
                                                                     random_state=0)),
        "morph_hist_gbm": ("morph", lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                            random_state=0)),
        "morph_svm_rbf": ("morph", lambda: make_pipeline(StandardScaler(), SVC(C=10, probability=True,
                                                                                random_state=0))),
        "dinov2_s_logreg": ("dinov2_s", lr_grid),
        "dinov2_b_logreg": ("dinov2_b", lr_grid),
        "dinov2_l_logreg": ("dinov2_l", lr_grid),
        "dinov2_l+morph_logreg": ("dinov2_l+morph", lr_grid),
        "dinov2_b+morph_logreg": ("dinov2_b+morph", lr_grid),
        "dinov2_l+morph_ordinal_logreg": ("dinov2_l+morph", lambda: OrdinalLR(C=0.01)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--emb", default="embeddings_448.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    sd, out = Path(a.synth), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    real = list(csv.DictReader(open(sd / "real_manifest.csv", encoding="utf-8")))
    feats = json.loads((sd / "features.json").read_text())
    emb = np.load(sd / a.emb)
    kidx = {k: i for i, k in enumerate(emb["keys"])}

    def mat(keys, name):
        blocks = []
        for part in name.split("+"):
            if part == "morph":
                m = np.array([[feats[k].get(f, np.nan) for f in MORPH_KEYS] for k in keys], float)
                med = np.nanmedian(np.array([[feats[k].get(f, np.nan) for f in MORPH_KEYS]
                                             for k in feats if "error" not in feats[k]], float), 0)
                m = np.where(np.isfinite(m), m, med)
                blocks.append(m)
            else:
                blocks.append(emb[part][[kidx[k] for k in keys]])
        return np.concatenate(blocks, 1)

    skeys = ["S|" + r["synth_id"] for r in syn]
    rkeys = ["R|" + r["image_id"] for r in real]
    y = np.array([int(r["label_ordinal"]) for r in syn])
    groups = np.array([r["leakage_group"] for r in syn])
    strat = np.array([f"{r['magnification']}" for r in syn])
    rgroups = np.array([r["leakage_group"] for r in real])
    results, oof_store = {}, {}

    # zero-training rule baseline
    rule = np.array([RULE_MAP[feats[k].get("rule_grade", "CONTROL")] for k in skeys])
    rreal = np.array([RULE_MAP[feats[k].get("rule_grade", "CONTROL")] for k in rkeys])
    results["rule_provisional_grader"] = {"pooled": metrics(y, rule), "fold_mean": None,
                                          **bootstrap(y, rule, groups),
                                          "real_pred_counts": np.bincount(rreal, minlength=4).tolist(),
                                          "real_control_rate": float((rreal == 0).mean()), "seconds": 0}
    print("rule", round(results["rule_provisional_grader"]["pooled"]["macro_f1"], 3), flush=True)

    cands = candidates()
    if a.only:
        cands = {k: v for k, v in cands.items() if k in a.only.split(",")}
    for name, (fs, factory) in cands.items():
        t0 = time.time()
        X, Xr = mat(skeys, fs), mat(rkeys, fs)
        fold_m, pooled = [], []
        real_votes = np.zeros((len(real), 4))
        for rep in range(a.repeats):
            oof = np.zeros((len(y), 4))
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=rep)
            for tr, te in cv.split(X, strat, groups):
                m = factory()
                if isinstance(m, GridSearchCV):
                    m.fit(X[tr], y[tr], groups=groups[tr])
                else:
                    m.fit(X[tr], y[tr])
                oof[te] = m.predict_proba(X[te])
                fold_m.append(metrics(y[te], oof[te].argmax(1)))
                held = np.isin(rgroups, np.unique(groups[te]))
                if held.any():
                    real_votes[held] += m.predict_proba(Xr[held])
            pooled.append(oof)
            if rep == 0:
                oof_store[name] = oof
        P = np.mean(pooled, 0)
        pred = P.argmax(1)
        rp = real_votes.argmax(1)
        fm = {k: [float(np.mean([f[k] for f in fold_m])), float(np.std([f[k] for f in fold_m]))]
              for k in ("accuracy", "macro_f1", "balanced_accuracy", "qwk", "mae_grades")}
        results[name] = {"features": fs, "pooled": metrics(y, oof_store[name].argmax(1)), "fold_mean": fm,
                         **bootstrap(y, oof_store[name].argmax(1), groups),
                         "confusion": confusion_matrix(y, oof_store[name].argmax(1), labels=range(4)).tolist(),
                         "real_pred_counts": np.bincount(rp, minlength=4).tolist(),
                         "real_control_rate": float((rp == 0).mean()), "seconds": round(time.time() - t0, 1)}
        print(name, "F1 %.3f±%.3f QWK %.3f real-control %.2f (%ss)" % (
            fm["macro_f1"][0], fm["macro_f1"][1], fm["qwk"][0], results[name]["real_control_rate"],
            results[name]["seconds"]), flush=True)
    (out / "benchmark.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(out / "oof_seed0.npz", keys=np.array(skeys), y=y,
                        **{k.replace("+", "_plus_"): v for k, v in oof_store.items()})
    rows = []
    for k, r in results.items():
        fm = r["fold_mean"]
        rows.append([k, r.get("features", "rule"),
                     f"{fm['macro_f1'][0]:.3f} ± {fm['macro_f1'][1]:.3f}" if fm else f"{r['pooled']['macro_f1']:.3f}",
                     f"{r['pooled']['accuracy']:.3f}", f"{r['pooled']['balanced_accuracy']:.3f}",
                     f"{r['pooled']['qwk']:.3f}", f"{r['pooled']['mae_grades']:.3f}",
                     "{:.3f}–{:.3f}".format(*r["macro_f1_ci95"]), f"{r['real_control_rate']:.2f}"])
    rows.sort(key=lambda x: -float(x[2].split()[0]))
    md = ["| Model | Features | Macro-F1 (fold mean ± SD) | Accuracy | Bal. acc. | QWK | MAE | Macro-F1 95% CI | "
          "Real images called Control |", "|" + "---|" * 9]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    (out / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
