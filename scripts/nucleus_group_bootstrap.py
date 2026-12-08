"""Group-level bootstrap confidence interval for out-of-fold metrics (protocol §6).

Resamples independence groups (cornea when recorded, else duplicate family) with replacement, not images and never
augmented views. Works on any OOF CSV with columns image_id, repeat_seed, true, pred (classical or fine-tuned runs).
Within each repeat seed every image has one OOF prediction; the bootstrap statistic is the mean over seeds.

  python scripts/nucleus_group_bootstrap.py runs_hpc/<run>/oof_predictions_selected.csv --task severity
  -> prints and writes <csv stem>_bootstrap.json (macro-F1, balanced accuracy, QWK*, ordinal MAE*; *severity only)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import CONDITION_CLASSES, SEVERITY_CLASSES  # noqa: E402


def load_groups(task: str) -> dict[str, str]:
    from cornea_ml.nucleus.tasks import load_task
    t = load_task(task)
    return dict(zip(t.ids, t.groups.tolist()))


def metrics(y: np.ndarray, p: np.ndarray, classes: list[str], ordinal: bool) -> dict[str, float]:
    out = {"macro_f1": float(f1_score(y, p, labels=classes, average="macro", zero_division=0)),
           "balanced_accuracy": float(balanced_accuracy_score(y, p))}
    if ordinal:
        idx = {c: i for i, c in enumerate(classes)}
        yi, pi = np.array([idx[v] for v in y]), np.array([idx[v] for v in p])
        out["qwk"] = float(cohen_kappa_score(yi, pi, weights="quadratic")) if len(set(yi)) > 1 else float("nan")
        out["ordinal_mae"] = float(np.abs(yi - pi).mean())
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("oof_csv", type=Path)
    ap.add_argument("--task", choices=["severity", "condition"], required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore", category=UserWarning)  # resamples may miss a class; handled explicitly

    classes = list(SEVERITY_CLASSES if a.task == "severity" else CONDITION_CLASSES)
    ordinal = a.task == "severity"
    groups = load_groups(a.task)
    with a.oof_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_seed: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_seed[r["repeat_seed"]].append(r)
    missing = {r["image_id"] for r in rows} - set(groups)
    if missing:
        print(f"ERROR: {len(missing)} OOF image_ids not in the task (different labels/manifest?)", file=sys.stderr)
        return 1
    gids = sorted({groups[r["image_id"]] for r in rows})
    point = {k: float(np.nanmean([metrics(np.array([r["true"] for r in rs]), np.array([r["pred"] for r in rs]),
                                          classes, ordinal)[k] for rs in by_seed.values()]))
             for k in metrics(np.array(classes), np.array(classes), classes, ordinal)}
    rng = np.random.default_rng(a.seed)
    seed_rows = {s: defaultdict(list) for s in by_seed}
    for s, rs in by_seed.items():
        for r in rs:
            seed_rows[s][groups[r["image_id"]]].append(r)
    boots: dict[str, list[float]] = defaultdict(list)
    for _ in range(a.n_boot):
        pick = rng.choice(gids, size=len(gids), replace=True)
        per_seed = []
        for s in by_seed:
            rs = [r for g in pick for r in seed_rows[s][g]]
            y, p = np.array([r["true"] for r in rs]), np.array([r["pred"] for r in rs])
            if len(set(y)) < 2:
                continue
            per_seed.append(metrics(y, p, classes, ordinal))
        for k in point:
            vals = [m[k] for m in per_seed if np.isfinite(m[k])]
            if vals:
                boots[k].append(float(np.mean(vals)))
    groups_per_class = {c: len({groups[r["image_id"]] for r in rows if r["true"] == c}) for c in classes}
    result = {"oof_csv": str(a.oof_csv), "task": a.task, "n_groups": len(gids), "groups_per_class": groups_per_class,
              "n_boot": a.n_boot, "point_estimate_mean_over_seeds": point,
              "ci95_group_bootstrap": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boots.items()},
              "note": "groups resampled with replacement; indicative only when any class has < 10 groups"}
    out = a.oof_csv.with_name(a.oof_csv.stem + "_bootstrap.json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for k, v in point.items():
        lo, hi = result["ci95_group_bootstrap"].get(k, [float("nan")] * 2)
        print(f"{k:18s} {v:.3f}  95% group-bootstrap CI [{lo:.3f}, {hi:.3f}]")
    print(f"groups per class: {groups_per_class} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
