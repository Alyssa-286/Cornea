"""Extra evaluation metrics for the sev3 benchmark, computed from saved out-of-fold (OOF) predictions.

For every candidate (classical oof_seed0.npz + fine-tuned *_oof.npz, repeat 0 / cv-seed 0):
  * macro-F1 / accuracy / QWK with 95% CIs from a group bootstrap (resampling real-parent leakage groups, 2000 draws);
  * macro one-vs-rest ROC-AUC;
  * calibration: expected calibration error (ECE, 15 equal-width bins on the top-class probability) and the
    multi-class Brier score;
  * paired group-bootstrap difference in macro-F1 between the selected model and each other candidate
    (95% CI and two-sided bootstrap p-value);
  * a post-hoc probability-averaging ensemble of the top fine-tuned model and the best frozen foundation model.
    It is reported for information only and was not part of the pre-registered selection.

Writes reports/NUCLEUS_SEV3/results/<ds>/extra_metrics.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "NUCLEUS_SEV3" / "results"
CLASSES = ["Control", "Mild", "Moderate", "Severe"]


def metrics(y, p):
    pred = p.argmax(1)
    return {"macro_f1": f1_score(y, pred, average="macro"), "accuracy": accuracy_score(y, pred),
            "qwk": cohen_kappa_score(y, pred, weights="quadratic")}


def ece(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def brier(y, p):
    oh = np.eye(p.shape[1])[y]
    return float(((p - oh) ** 2).sum(1).mean())


def boot_idx(groups, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    for _ in range(n_boot):
        yield np.concatenate([members[g] for g in rng.choice(ug, len(ug), replace=True)])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", default="v1")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    d = RES / a.ds
    man = {r["synth_id"]: r for r in csv.DictReader(open(RES.parent / f"data_{a.ds}" / "manifest.csv", encoding="utf-8"))}
    order = list(man)  # manifest order = the order used by every script
    groups = np.array([man[s]["leakage_group"] for s in order])
    y_man = np.array([int(man[s]["label_ordinal"]) for s in order])

    probs: dict[str, np.ndarray] = {}
    c = np.load(d / "classical" / "oof_seed0.npz", allow_pickle=True)
    pos = {k.split("|", 1)[1]: i for i, k in enumerate(c["keys"])}
    idx = np.array([pos[s] for s in order])
    assert (c["y"][idx] == y_man).all(), "classical OOF labels do not match the manifest"
    for k in c.files:
        if k not in ("keys", "y"):
            probs[k.replace("_plus_", "+")] = c[k][idx]
    for f in sorted((d / "finetune").glob("*_oof.npz")):
        if "__cvseed" in f.name:
            continue
        z = np.load(f)
        assert (z["y"] == y_man).all(), f"{f.name}: OOF labels do not match the manifest order"
        probs["finetune_" + f.name[:-len("_oof.npz")]] = z["oof"]

    # post-hoc ensemble (information only): top fine-tuned + best frozen foundation model by point macro-F1
    point = {k: metrics(y_man, p)["macro_f1"] for k, p in probs.items()}
    ft = max((k for k in probs if k.startswith("finetune_")), key=point.get)
    fm = max((k for k in probs if k.startswith("dinov2")), key=point.get)
    ens_name = f"ensemble_posthoc({ft}+{fm})"
    probs[ens_name] = (probs[ft] / probs[ft].sum(1, keepdims=True) + probs[fm] / probs[fm].sum(1, keepdims=True)) / 2

    sel = "finetune_convnext_tiny__corn" if "finetune_convnext_tiny__corn" in probs else ft
    draws = list(boot_idx(groups, a.boot))
    out = {"dataset": a.ds, "n_images": len(order), "n_groups": int(len(np.unique(groups))), "bootstrap": a.boot,
           "selected": sel, "ensemble": ens_name, "models": {}}
    sel_f1 = np.array([f1_score(y_man[i], probs[sel][i].argmax(1), average="macro") for i in draws])
    for k, p in probs.items():
        p = p / p.sum(1, keepdims=True)
        m = metrics(y_man, p)
        bs = np.array([[f1_score(y_man[i], p[i].argmax(1), average="macro"), accuracy_score(y_man[i], p[i].argmax(1)),
                        cohen_kappa_score(y_man[i], p[i].argmax(1), weights="quadratic")] for i in draws])
        rec = {**{kk: round(float(v), 4) for kk, v in m.items()},
               "macro_f1_ci95": [round(float(x), 4) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
               "accuracy_ci95": [round(float(x), 4) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
               "qwk_ci95": [round(float(x), 4) for x in np.percentile(bs[:, 2], [2.5, 97.5])],
               "roc_auc_ovr_macro": round(float(roc_auc_score(y_man, p, multi_class="ovr", average="macro")), 4),
               "ece": round(ece(y_man, p), 4), "brier": round(brier(y_man, p), 4)}
        if k != sel:
            diff = sel_f1 - bs[:, 0]
            rec["delta_f1_vs_selected"] = {"mean": round(float(diff.mean()), 4),
                                           "ci95": [round(float(x), 4) for x in np.percentile(diff, [2.5, 97.5])],
                                           "p_two_sided": round(float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))), 4)}
        out["models"][k] = rec
        print(f"{k:55s} F1 {rec['macro_f1']:.3f} [{rec['macro_f1_ci95'][0]:.3f}-{rec['macro_f1_ci95'][1]:.3f}] "
              f"AUC {rec['roc_auc_ovr_macro']:.3f} ECE {rec['ece']:.3f} Brier {rec['brier']:.3f}")
    (d / "extra_metrics.json").write_text(json.dumps(out, indent=1))
    print("wrote", d / "extra_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
