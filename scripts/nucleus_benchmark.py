"""Phase 4-7: features, leakage-safe benchmark, model selection and final fit for Nucleus.

Usage (project root):
    .venv_app\\Scripts\\python.exe scripts/nucleus_benchmark.py --task condition     # exploratory condition pilot
    .venv_app\\Scripts\\python.exe scripts/nucleus_benchmark.py --task severity      # blocked until expert labels exist

Outputs go to runs/nucleus_<task>_<timestamp>/ ; summary copies go to datasets/Nucleus/reports and
datasets/Nucleus/manifests / splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import (CONDITION_CLASSES, CONDITION_NOTICE, DATASETS, NUCLEUS_ROOT, SEVERITY_BLOCKED_NOTICE,  # noqa: E402
                               SEVERITY_CLASSES)
from cornea_ml.nucleus import benchmark as bm  # noqa: E402
from cornea_ml.nucleus.augment import CANONICAL_SIZE, POLICIES, generate_views  # noqa: E402
from cornea_ml.nucleus.imaging import PREPROCESS_CONFIG, open_image, preprocess  # noqa: E402
from cornea_ml.nucleus.inventory import read_csv, write_csv  # noqa: E402

FEATURE_SETS = ("handcrafted", "dinov2_small", "resnet18", "efficientnet_b0", "mobilenet_v3_large")
MODELS = ("logreg", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "hist_gb", "xgboost")
SEEDS = [42, 43, 44]


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(p.resolve())


def jdump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def compute_features(rows, cache_dir: Path, n_jobs: int = 6) -> tuple[dict, dict, dict]:
    from joblib import Parallel, delayed
    from cornea_ml.nucleus.embed import FrozenEncoder, describe
    from cornea_ml.nucleus.features import handcrafted_features

    key = hashlib.sha256(("|".join(r["sha256"] for r in rows) + f"|{CANONICAL_SIZE}|standard8|v1").encode()).hexdigest()[:16]
    cache = cache_dir / f"features_{key}.npz"
    view_names = [s.name for s in POLICIES["standard8"]]
    if cache.is_file():
        data = np.load(cache, allow_pickle=True)
        feats = {k[5:]: data[k] for k in data.files if k.startswith("orig_")}
        views = {k[5:]: data[k] for k in data.files if k.startswith("view_")}
        provenance = json.loads(str(data["provenance"]))
        log(f"loaded feature cache {cache.name}")
    else:
        planes, vplanes = [], []
        for r in rows:
            p = preprocess(open_image(DATASETS / r["relative_path"]), CANONICAL_SIZE)
            planes.append(p)
            vplanes.append([v[1] for v in generate_views(p, r["image_id"], "standard8", 42)])
        flat_views = [v for vs in vplanes for v in vs]
        n, k = len(planes), len(view_names)
        feats, views, provenance = {}, {}, {}
        t = time.perf_counter()
        hc = Parallel(n_jobs=n_jobs)(delayed(handcrafted_features)(p) for p in planes + flat_views)
        names = sorted(hc[0])
        mat = np.array([[h.get(c, np.nan) for c in names] for h in hc], dtype=np.float64)
        feats["handcrafted"], views["handcrafted"] = mat[:n], mat[n:].reshape(n, k, -1)
        provenance["handcrafted"] = {"feature_names": names, "seconds": round(time.perf_counter() - t, 1)}
        log(f"handcrafted: {mat.shape[1]} features in {provenance['handcrafted']['seconds']}s")
        for enc_name in FEATURE_SETS[1:]:
            t = time.perf_counter()
            enc = FrozenEncoder(enc_name)
            emb = enc.transform(planes + flat_views)
            feats[enc_name], views[enc_name] = emb[:n], emb[n:].reshape(n, k, -1)
            provenance[enc_name] = {**describe(enc_name), **enc.provenance, "dim": int(emb.shape[1]), "seconds": round(time.perf_counter() - t, 1)}
            log(f"{enc_name}: dim {emb.shape[1]} in {provenance[enc_name]['seconds']}s")
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **{f"orig_{k2}": v for k2, v in feats.items()}, **{f"view_{k2}": v for k2, v in views.items()},
                            provenance=json.dumps(provenance))
    feats["dinov2_small+handcrafted"] = np.concatenate([feats["dinov2_small"], feats["handcrafted"]], axis=1)
    views["dinov2_small+handcrafted"] = np.concatenate([views["dinov2_small"], views["handcrafted"]], axis=2)
    by_policy = {"standard8": views}
    for pol, specs in POLICIES.items():
        if pol in ("none", "standard8"):
            continue
        sel = [view_names.index(s.name) for s in specs]
        by_policy[pol] = {fs: v[:, sel, :] for fs, v in views.items()}
    return feats, by_policy, provenance


def severity_gate(rows, labels_path: Path) -> tuple[dict[str, str], list[str]]:
    """Verified labels restricted to ``rows`` and the list of problems that block training (empty = ready)."""
    from cornea_ml.nucleus.tasks import severity_problems, verified_labels
    labels = verified_labels(read_csv(labels_path)) if labels_path.is_file() else {}
    eligible = {r["image_id"] for r in rows}
    labels = {k: v for k, v in labels.items() if k in eligible}
    return labels, severity_problems(rows, labels)


def plot_confusion(cm, classes, title, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=130)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=9, color="white" if norm[i, j] > 0.55 else "#1b2a3a")
    ax.set_xticks(range(len(classes)), classes, rotation=20); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Recorded condition"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out); plt.close(fig)


def plot_comparison(results, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = sorted([r for r in results if r["policy"] in ("standard8", "none") and (r["policy"] == "standard8" or r["model"] in ("majority", "magnification_only"))],
                key=lambda r: r["outer_macro_f1_mean"])
    fig, ax = plt.subplots(figsize=(8, max(4, 0.23 * len(rs))), dpi=120)
    labels = [f"{r['feature_set']} / {r['model']}" for r in rs]
    colors = ["#9aa5b1" if r["model"] in ("majority", "magnification_only") else "#2a6fdb" for r in rs]
    ax.barh(labels, [r["outer_macro_f1_mean"] for r in rs], xerr=[r["outer_macro_f1_sd"] for r in rs], color=colors, ecolor="#555", capsize=2)
    ax.set_xlabel("Mean outer-fold macro-F1 (3 x 5-fold stratified group CV)"); ax.set_xlim(0, 1)
    ax.tick_params(axis="y", labelsize=7); fig.tight_layout(); out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out); plt.close(fig)


def main() -> int:
    global SEEDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["condition", "severity"], default="condition")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--full-grid", action="store_true",
                    help="also run HistGradientBoosting on every embedding set (slow on a laptop CPU; intended for HPC). "
                         "By default HistGB runs on handcrafted features only; XGBoost covers boosting for embeddings.")
    ap.add_argument("--output-root", default=str(ROOT / "runs"))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="outer CV repeat seeds (must match the fine-tuning runs)")
    ap.add_argument("--folds", type=int, default=5, help="outer StratifiedGroupKFold splits (must match the fine-tuning runs)")
    ap.add_argument("--features-only", action="store_true",
                    help="only compute/cache features (handcrafted + frozen CNN + DINOv2 embeddings) and write features_manifest.json")
    ap.add_argument("--update-dataset-files", action=argparse.BooleanOptionalAction, default=True,
                    help="also refresh datasets/Nucleus/splits, manifests and LATEST pointer (disable on HPC: --no-update-dataset-files)")
    args = ap.parse_args()
    SEEDS = list(args.seeds)
    started = time.perf_counter()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    manifest = read_csv(NUCLEUS_ROOT / "manifests" / "nucleus_image_manifest.csv")
    reports = NUCLEUS_ROOT / "reports"

    if args.task == "severity":
        pool = [r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative" and r["standard_export"] == "True"]
        labels, problems = severity_gate(pool, NUCLEUS_ROOT / "annotations" / "nucleus_labels.csv")
        if problems:
            blocker = {"task": "Nucleus four-class severity (Control < Mild < Moderate < Severe)", "status": "blocked",
                       "checked_utc": stamp, "verified_labels": len(labels),
                       "verified_by_class": dict(Counter(labels.values())), "eligible_unique_images": len(pool),
                       "problems": problems, "notice": SEVERITY_BLOCKED_NOTICE,
                       "how_to_unblock": ["Experts fill severity_label, annotator and annotation_date in datasets/Nucleus/annotations/nucleus_labels.csv (or in CorneaScope > Nucleus > Annotation)",
                                          "Record specimen_id (cornea) wherever known so validation can group by cornea",
                                          "Each class needs >= 2 (ideally >= 5) independent groups",
                                          "Re-run: scripts/nucleus_augment.py then scripts/nucleus_benchmark.py --task severity"]}
            jdump(reports / "nucleus_severity_training_blocker.json", blocker)
            log("severity training BLOCKED: " + "; ".join(problems))
            return 0
        models = MODELS + ("ordinal_logreg",)
    else:
        models = MODELS
    from cornea_ml.nucleus.tasks import load_task
    task = load_task(args.task)  # single shared definition of rows/labels/groups (same as scripts/nucleus_finetune.py)
    rows, y, classes, order = task.rows, task.y, task.classes, task.ordinal_order

    out_root = Path(args.output_root).resolve()
    if args.features_only:
        cache_dir = out_root / "nucleus_feature_cache"
        _, _, fprov = compute_features(rows, cache_dir, n_jobs=args.jobs)
        cache = sorted(cache_dir.glob("features_*.npz"), key=lambda q: q.stat().st_mtime)[-1]
        from cornea_ml.nucleus import provenance as _prov
        jdump(out_root / f"features_manifest_{args.task}.json", {
            "task": args.task, "n_images": len(rows), "image_ids": [r["image_id"] for r in rows], "cache_file": rel(cache),
            "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
            "feature_sets": {k: {kk: vv for kk, vv in v.items() if kk != "feature_names"} for k, v in fprov.items()},
            "provenance": _prov.collect(seeds=[42], config={"stage": "features", "policy": "standard8"})})
        log(f"features cached: {rel(cache)}")
        return 0
    run_dir = out_root / f"nucleus_{args.task}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log(f"{len(rows)} images; classes {dict(Counter(y))}; run {run_dir.name}")
    from cornea_ml.nucleus import provenance as _prov
    run_prov = _prov.write(run_dir / "run_provenance.json", seeds=SEEDS,
                           config={"task": args.task, "folds": args.folds, "full_grid": args.full_grid, "jobs": args.jobs, "models": list(models),
                                   "feature_sets": list(FEATURE_SETS)}, extra={"task_notes": task.notes, "n_originals": len(rows)})
    feats, views, provenance = compute_features(rows, out_root / "nucleus_feature_cache", n_jobs=args.jobs)
    ds = bm.Dataset(ids=[r["image_id"] for r in rows], y=y, groups=task.groups,
                    magnification=np.array([r["magnification"] for r in rows], dtype=object),
                    features=feats, view_features=views, classes=classes)
    splits = bm.outer_splits(ds, SEEDS, n_splits=args.folds)

    # ---- split manifests
    split_rows = []
    for seed, k, tr, va in splits:
        for i in va:
            split_rows.append({"image_id": ds.ids[i], "filename": rows[i]["filename"], "leakage_group": ds.groups[i], "label": ds.y[i],
                               "magnification": rows[i]["magnification"], "repeat_seed": seed, "outer_fold": k, "role": "validation (original, never augmented)"})
    write_csv(run_dir / "fold_assignments.csv", split_rows, list(split_rows[0]))

    # ---- benchmark
    results = []
    cands = [("handcrafted", "majority", "none"), ("magnification", "magnification_only", "none")]
    cands += [(fs, m, "standard8") for fs in list(FEATURE_SETS) + ["dinov2_small+handcrafted"] for m in models
              if args.full_grid or m != "hist_gb" or fs == "handcrafted"]
    skipped = [] if args.full_grid else [f"{fs}/hist_gb" for fs in list(FEATURE_SETS)[1:] + ["dinov2_small+handcrafted"]]
    for fs, m, pol in cands:
        t = time.perf_counter()
        res = bm.evaluate_candidate(ds, fs, m, pol, splits, n_jobs=args.jobs)
        res["seconds"] = round(time.perf_counter() - t, 1)
        results.append(res)
        log(f"{fs:26s} {m:18s} {pol:9s} macroF1 {res['outer_macro_f1_mean']:.3f} +- {res['outer_macro_f1_sd']:.3f}  ({res['seconds']}s)")
    # augmentation ablation for the three best standard8 candidates (reported; policy is pre-declared, not re-selected)
    top3 = sorted([r for r in results if r["policy"] == "standard8"], key=lambda r: -r["outer_macro_f1_mean"])[:3]
    for r in top3:
        for pol in ("none", "dihedral4"):
            res = bm.evaluate_candidate(ds, r["feature_set"], r["model"], pol, splits, n_jobs=args.jobs)
            res["seconds"] = 0
            results.append(res)
            log(f"ablation {r['feature_set']}/{r['model']} {pol}: {res['outer_macro_f1_mean']:.3f}")

    best = bm.select_best([r for r in results if r["policy"] == "standard8"] + [r for r in results if r["model"] in ("majority", "magnification_only")])
    params, inner = bm.final_params(ds, best["feature_set"], best["model"], "standard8")
    final = bm.fit_final(ds, best["feature_set"], best["model"], params, "standard8")
    xtr = ds.features[best["feature_set"]]
    train_proba = bm._align(final.predict_proba(xtr), list(final.classes_), classes)
    train_metrics = bm.metrics(ds.y, train_proba, classes, order)
    oof_first = best["pooled_metrics_first_repeat"]

    # per-magnification breakdown of the selected candidate's OOF predictions (all repeats)
    mag_of = {r["image_id"]: r["magnification"] for r in rows}
    by_mag = {}
    for mag in sorted(set(mag_of.values())):
        sub = [o for o in best["oof"] if mag_of[o["image_id"]] == mag]
        if sub:
            by_mag[mag] = {"n_predictions": len(sub), "accuracy": float(np.mean([o["true"] == o["pred"] for o in sub])),
                           "true_class_counts_per_repeat": {c: v // len(SEEDS) for c, v in Counter(o["true"] for o in sub).items()}}

    # ---- artifacts
    comp_fields = ["feature_set", "model", "policy", "outer_macro_f1_mean", "outer_macro_f1_sd", "outer_balanced_accuracy_mean",
                   "pooled_oof_macro_f1_mean_over_repeats", "pooled_oof_balanced_accuracy_mean_over_repeats", "pooled_oof_mcc_mean_over_repeats", "seconds"]
    comp = sorted(results, key=lambda r: -r["outer_macro_f1_mean"])
    write_csv(run_dir / "model_comparison.csv", comp, comp_fields)
    oof_fields = ["repeat_seed", "outer_fold", "image_id", "true", "pred"] + [f"p_{c}" for c in classes]
    write_csv(run_dir / "oof_predictions_selected.csv", best["oof"], oof_fields)
    all_oof = [{"candidate": f"{r['feature_set']}/{r['model']}/{r['policy']}", **o} for r in results for o in r["oof"]]
    write_csv(run_dir / "oof_predictions_all_candidates.csv", all_oof, ["candidate"] + oof_fields)
    per_class = [{"candidate": f"{r['feature_set']}/{r['model']}/{r['policy']}", "class": c, **v}
                 for r in results for c, v in r["pooled_metrics_first_repeat"]["per_class"].items()]
    write_csv(run_dir / "per_class_metrics_all.csv", per_class, ["candidate", "class", "precision", "recall", "f1", "specificity", "support"])
    with (run_dir / "selected_pipeline.pkl").open("wb") as fh:
        pickle.dump(final, fh)
    model_sha = hashlib.sha256((run_dir / "selected_pipeline.pkl").read_bytes()).hexdigest()
    plot_confusion(oof_first["confusion_matrix"], classes, f"Out-of-fold (repeat seed 42): {best['feature_set']} / {best['model']}", run_dir / "confusion_matrix_oof.png")
    plot_comparison(results, run_dir / "model_comparison.png")

    baselines = {r["model"]: {"outer_macro_f1_mean": r["outer_macro_f1_mean"], "outer_macro_f1_sd": r["outer_macro_f1_sd"]}
                 for r in results if r["model"] in ("majority", "magnification_only")}
    ablation = [{"feature_set": r["feature_set"], "model": r["model"], "policy": r["policy"], "views_per_image": len(POLICIES[r["policy"]]),
                 "outer_macro_f1_mean": r["outer_macro_f1_mean"], "outer_macro_f1_sd": r["outer_macro_f1_sd"]}
                for r in results if (r["feature_set"], r["model"]) in {(t["feature_set"], t["model"]) for t in top3}]
    import sklearn, torch, transformers
    metrics_doc = {
        "task": "Nucleus experimental-condition pilot (nominal 4-class)" if args.task == "condition" else "Nucleus four-class severity (ordinal)",
        "notice": CONDITION_NOTICE if args.task == "condition" else "",
        "classes": classes, "class_counts": dict(Counter(ds.y.tolist())), "n_images": len(rows),
        "n_leakage_groups": int(len(set(ds.groups))), "validation": {
            "scheme": f"StratifiedGroupKFold({args.folds}) x {len(SEEDS)} repeats (seeds {SEEDS}); inner StratifiedGroupKFold(3) for hyper-parameters",
            "grouping": "; ".join(task.notes) + " | leakage groups = exact-duplicate + near-duplicate (same-field) families",
            "augmentation": "standard8 views of outer-train images only; validation uses untouched originals",
            "independent_test_set": None,
            "independent_test_note": "No independent cornea/specimen group exists (no specimen IDs; each condition was imaged in its own session). No held-out test score is reported.",
        },
        "selected": {"feature_set": best["feature_set"], "model": best["model"], "policy": "standard8", "final_params": params,
                     "final_param_search": inner, "selection_rule": best["selection_rule"], "tied_candidates": best["tied_candidates"],
                     "model_sha256": model_sha},
        "training_performance": {"note": "Final model evaluated on its own training originals - NOT a generalisation estimate.",
                                 "macro_f1": train_metrics["macro_f1"], "balanced_accuracy": train_metrics["balanced_accuracy"],
                                 "accuracy": train_metrics["accuracy"]},
        "cross_validation": {"outer_macro_f1_mean": best["outer_macro_f1_mean"], "outer_macro_f1_sd": best["outer_macro_f1_sd"],
                             "outer_balanced_accuracy_mean": best["outer_balanced_accuracy_mean"],
                             "pooled_oof_macro_f1_mean_over_repeats": best["pooled_oof_macro_f1_mean_over_repeats"],
                             "pooled_oof_balanced_accuracy_mean_over_repeats": best["pooled_oof_balanced_accuracy_mean_over_repeats"],
                             "pooled_oof_mcc_mean_over_repeats": best["pooled_oof_mcc_mean_over_repeats"],
                             "pooled_oof_first_repeat": oof_first, "fold_macro_f1": best["fold_macro_f1"]},
        "baselines": baselines, "augmentation_ablation": ablation, "oof_by_magnification": by_mag,
        "not_run_locally": {"candidates": skipped,
                            "reason": "On the laptop CPU, HistGradientBoosting took 47-467 s per candidate on the 156 handcrafted features "
                                      "(varying with load) and ran for more than 19 minutes without finishing on the 768-d DINOv2 features. "
                                      "XGBoost covers gradient boosting for every embedding set. Run with --full-grid on HPC "
                                      "(scripts/hpc/nucleus_job.sbatch) to include them."} if skipped else {},
        "preprocessing": PREPROCESS_CONFIG, "feature_provenance": {k: {kk: vv for kk, vv in v.items() if kk != "feature_names"} for k, v in provenance.items()},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
                        "torch": torch.__version__, "transformers": transformers.__version__, "platform": platform.platform(),
                        "compute": run_prov["host"] + (f" (Slurm job {run_prov['slurm'].get('SLURM_JOB_ID')})" if run_prov["slurm"].get("SLURM_JOB_ID") else " (no Slurm job)")
                                   + (f"; GPU {run_prov['gpu'].get('devices')}" if run_prov["gpu"].get("cuda_available") else "; CPU only")},
        "provenance_file": "run_provenance.json",
        "run_dir": rel(run_dir), "runtime_seconds": round(time.perf_counter() - started, 1), "created_utc": stamp,
    }
    jdump(run_dir / "metrics.json", metrics_doc)
    jdump(run_dir / "model_comparison.json", [{k: r[k] for k in comp_fields + ["selected_params_per_fold"]} for r in comp])
    jdump(run_dir / "feature_schema.json", {"handcrafted": provenance["handcrafted"]["feature_names"]})

    (run_dir / "COMPLETE").write_text(stamp, encoding="utf-8")
    (out_root / f"LATEST_nucleus_{args.task}.txt").write_text(rel(run_dir), encoding="utf-8")
    if not args.update_dataset_files:
        log(f"selected {best['feature_set']}/{best['model']}: outer macro-F1 {best['outer_macro_f1_mean']:.3f} +- {best['outer_macro_f1_sd']:.3f}; "
            f"dataset files left untouched (--no-update-dataset-files); runtime {metrics_doc['runtime_seconds']}s")
        return 0
    # ---- dataset-level split files and report copies
    splits_dir = NUCLEUS_ROOT / "splits"
    base_fields = ["image_id", "filename", "relative_path", "condition", "magnification", "leakage_group"]
    write_csv(splits_dir / "train.csv", [{**{k: r[k] for k in base_fields}, "role": "final-model training (original + standard8 views)"} for r in rows], base_fields + ["role"])
    first = [s for s in split_rows if s["repeat_seed"] == SEEDS[0]]
    write_csv(splits_dir / "validation.csv", first, list(first[0]))
    write_csv(splits_dir / "test.csv", [], base_fields + ["note"])
    (splits_dir / "README.md").write_text(
        "# Nucleus splits\n\n- `train.csv`: the originals used to fit the final exported model (their augmented views are in "
        f"`../augmented/{'condition_pilot_train' if args.task == 'condition' else 'final_train'}/`).\n- `validation.csv`: outer-fold assignment (repeat seed 42) of the "
        "5-fold stratified *group* cross-validation. Validation images are untouched originals. Full assignments for all "
        "repeats: `../manifests/nucleus_split_manifest.csv`.\n- `test.csv`: **intentionally empty**. No independent "
        "specimen/cornea group exists (no cornea IDs; each condition was imaged in its own session), so no genuine "
        "held-out test set can be formed. No test score is reported.\n", encoding="utf-8")
    write_csv(NUCLEUS_ROOT / "manifests" / "nucleus_split_manifest.csv", split_rows, list(split_rows[0]))
    log(f"selected {best['feature_set']}/{best['model']} params={params}: outer macro-F1 {best['outer_macro_f1_mean']:.3f} +- {best['outer_macro_f1_sd']:.3f}; "
        f"baselines {json.dumps(baselines)}; runtime {metrics_doc['runtime_seconds']}s")
    (out_root / f"LATEST_nucleus_{args.task}.txt").write_text(rel(run_dir), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
