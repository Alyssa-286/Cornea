"""Domain-shift generalisation of the four-class severity models (frozen-feature candidates, CPU).

  cross-magnification   train on parents imaged at 40X, test on 63X parents, and the reverse
  cross-condition       train on untreated/undocumented parents (Control, H1), test on treated parents (Hypo, Hypo+Met,
                        Met), and the reverse
No parent (or duplicate group) is ever on both sides.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MORPH_KEYS = ["spacing_index", "spacing_cv", "gap_fraction", "area_cv", "irregular_fraction", "condensed_fraction",
              "fragment_ratio", "foreground_fraction", "focus_score", "density_scalefree", "area_q10_rel",
              "area_q90_rel", "small_fraction", "large_fraction", "inten_cv", "inten_q90_rel", "bright_small_fraction",
              "ecc_mean", "nn_q90_rel"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd = Path(a.synth)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    feats = json.loads((sd / "features.json").read_text())
    emb = np.load(sd / "embeddings_448.npz")
    ki = {k: i for i, k in enumerate(emb["keys"])}
    keys = ["S|" + r["synth_id"] for r in syn]
    y = np.array([int(r["label_ordinal"]) for r in syn])
    mag = np.array([r["magnification"] for r in syn])
    cond = np.array([r["source_condition"] for r in syn])
    M = np.array([[feats[k].get(f, np.nan) for f in MORPH_KEYS] for k in keys], float)
    M = np.where(np.isfinite(M), M, np.nanmedian(M, 0))
    sets = {"morph": M, "dinov2_s": emb["dinov2_s"][[ki[k] for k in keys]],
            "dinov2_l+morph": np.concatenate([emb["dinov2_l"][[ki[k] for k in keys]], M], 1)}
    untreated = np.isin(cond, ["Control", "H1 (undocumented)"])
    splits = {"train 40X -> test 63X": (mag == "40X", mag == "63X"),
              "train 63X -> test 40X": (mag == "63X", mag == "40X"),
              "train untreated -> test treated": (untreated, ~untreated),
              "train treated -> test untreated": (~untreated, untreated)}
    res = {}
    for sname, (tr, te) in splits.items():
        for fname, X in sets.items():
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01 if fname != "morph" else 1.0, max_iter=5000))
            m.fit(X[tr], y[tr])
            p = m.predict(X[te])
            res.setdefault(sname, {})[fname] = {
                "n_train": int(tr.sum()), "n_test": int(te.sum()),
                "macro_f1": round(f1_score(y[te], p, average="macro"), 4),
                "accuracy": round(accuracy_score(y[te], p), 4),
                "qwk": round(cohen_kappa_score(y[te], p, weights="quadratic"), 4)}
            print(sname, fname, res[sname][fname], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
