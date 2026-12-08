"""Realism of the synthetic images: how distinguishable are they from real micrographs?

  FD_DINOv2   Fréchet distance between real and synthetic image embeddings (DINOv2-B CLS+mean, the FD_DINOv2 metric
              of Stein et al., NeurIPS 2023). Lower = closer distributions.
  Disc. AUC   grouped 5-fold logistic regression trained to tell real originals from their synthetic CONTROL
              re-renderings (same parents). 0.5 = indistinguishable.
Computed per dataset (synth_v1 mechanism-only, synth_v2 diffusion-harmonised) and per class.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import linalg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fd(a: np.ndarray, b: np.ndarray) -> float:
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="data/synth_v1,data/synth_v2")
    ap.add_argument("--model", default="dinov2_b")
    ap.add_argument("--out", default="results/realism.json")
    a = ap.parse_args()
    res = {}
    for ds in a.datasets.split(","):
        sd = Path(ds)
        if not (sd / "embeddings_448.npz").is_file():
            continue
        emb = np.load(sd / "embeddings_448.npz")
        E = emb[a.model]
        keys = list(emb["keys"])
        syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
        real = list(csv.DictReader(open(sd / "real_manifest.csv", encoding="utf-8")))
        ki = {k: i for i, k in enumerate(keys)}
        R = E[[ki["R|" + r["image_id"]] for r in real]]
        out = {"fd_real_vs_class": {}}
        for cls in ("Control", "Mild", "Moderate", "Severe"):
            S = E[[ki["S|" + r["synth_id"]] for r in syn if r["label"] == cls]]
            out["fd_real_vs_class"][cls] = round(fd(R, S), 2)
        # real vs synthetic Control (variant 0 only -> balanced, same parents)
        ctrl = {r["parent_id"]: r for r in syn if r["label"] == "Control" and r["variant"] == "0"}
        X = np.concatenate([R, E[[ki["S|" + ctrl[r["image_id"]]["synth_id"]] for r in real]]])
        y = np.r_[np.zeros(len(R)), np.ones(len(R))]
        g = np.r_[[r["leakage_group"] for r in real], [r["leakage_group"] for r in real]]
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=4000)).fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        out["discriminator_auc_real_vs_synthetic_control"] = round(float(roc_auc_score(y, p)), 4)
        # reference: FD between two halves of the real set (sampling floor)
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(R))
        out["fd_real_half_vs_half_floor"] = round(fd(R[idx[: len(R) // 2]], R[idx[len(R) // 2:]]), 2)
        res[ds] = out
        print(ds, json.dumps(out))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
