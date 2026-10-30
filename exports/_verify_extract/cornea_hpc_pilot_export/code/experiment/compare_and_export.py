#!/usr/bin/env python3
"""Combine the completed classical benchmark with the DINOv2/hybrid benchmark, select a model
with a pre-declared rule, and export a portable inference bundle with a fresh-process test.

Selection rule (declared before the DINOv2 results were inspected):
  1. exclude candidates with any outer-fold error and the majority baseline;
  2. rank by mean outer-fold macro-F1;
  3. candidates within 0.01 of the best mean are tied; break ties by lower outer-fold SD,
     then higher pooled out-of-fold macro-F1, then simpler inputs
     (handcrafted < DINOv2-only < hybrid).
Training-set accuracy is never used.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import pickle
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FAMILY_ORDER = {"handcrafted": 0, "dinov2": 1, "hybrid": 2, "baseline": 3}
FAMILY_COLOR = {"baseline": "#8a8985", "handcrafted": "#2a78d6", "dinov2": "#eb6834", "hybrid": "#1baf7a"}
TIE_MARGIN = 0.01


def family(name: str) -> str:
    if name == "majority_baseline":
        return "baseline"
    if name.startswith("dinov2_"):
        return "dinov2"
    if name.startswith("hybrid_"):
        return "hybrid"
    return "handcrafted"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False, default=str), encoding="utf-8")


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--classical-run", required=True)
    ap.add_argument("--dinov2-run", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--report-dir", required=True, help="campaign report directory for comparison tables/plots")
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument("--smoke-images", required=True, help="directory of real PAMR JPEGs for the fresh-process test")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    project = Path(args.project_root).resolve()
    sys.path.insert(0, str(project / "src"))
    from cornea_ml.models import available_candidates
    import cornea_embed_models as cem

    classical, dino = Path(args.classical_run), Path(args.dinov2_run)
    bench = dino / "benchmark"
    report_dir, bundle = Path(args.report_dir), Path(args.bundle_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    if bundle.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {bundle}")

    runs = {"classical": json.loads((classical / "model_comparison.json").read_text()),
            "dinov2_hybrid": json.loads((bench / "model_comparison.json").read_text())}
    split_c = (classical / "split_assignments.csv").read_bytes()
    split_d = (bench / "split_assignments.csv").read_bytes()
    if split_c != split_d:
        raise RuntimeError("Outer split assignments differ between the classical and DINOv2 runs")
    classes = json.loads((classical / "metrics.json").read_text())["classes"]

    rows, per_class_rows, details = [], [], {}
    for source, payload in runs.items():
        for name, item in payload["models"].items():
            if item.get("outer_fold_macro_f1_mean") is None:
                rows.append({"model": name, "family": family(name), "source_run": source, "status": "incomplete", "errors": json.dumps(item.get("errors"))})
                continue
            oof = item["out_of_fold"]
            row = {"model": name, "family": family(name), "source_run": source, "status": "complete",
                   "outer_fold_macro_f1_mean": item["outer_fold_macro_f1_mean"], "outer_fold_macro_f1_sd": item["outer_fold_macro_f1_sd"],
                   **{f"fold{k + 1}_macro_f1": s for k, s in enumerate(item["outer_fold_macro_f1_scores"])},
                   "oof_macro_f1": oof["macro_f1"], "oof_balanced_accuracy": oof["balanced_accuracy"], "oof_accuracy": oof["accuracy"],
                   "oof_mcc": oof["mcc"], "oof_macro_ovr_roc_auc": oof["macro_ovr_roc_auc"], "oof_log_loss": oof["log_loss"],
                   "oof_brier": oof["multiclass_brier_score"], "errors": json.dumps(item.get("errors") or [])}
            for cls in classes:
                pc = oof["per_class"][cls]
                row[f"{cls}_f1"] = pc["f1"]
                per_class_rows.append({"model": name, "family": family(name), "class": cls, **pc})
            rows.append(row)
            details[name] = {**item, "family": family(name), "source_run": source}

    complete = [r for r in rows if r["status"] == "complete"]
    eligible = [r for r in complete if r["family"] != "baseline" and r["errors"] == "[]"]
    best = max(r["outer_fold_macro_f1_mean"] for r in eligible)
    tied = [r for r in eligible if best - r["outer_fold_macro_f1_mean"] <= TIE_MARGIN]
    chosen = sorted(tied, key=lambda r: (r["outer_fold_macro_f1_sd"], -r["oof_macro_f1"], FAMILY_ORDER[r["family"]], r["model"]))[0]
    selected = chosen["model"]
    complete.sort(key=lambda r: -r["outer_fold_macro_f1_mean"])
    for rank, r in enumerate(complete, 1):
        r["rank_by_mean_outer_macro_f1"] = rank
        r["selected"] = r["model"] == selected

    # paired per-fold comparison against the provisional classical choice
    ref = details["logistic_regression"]["outer_fold_macro_f1_scores"]
    paired = {}
    for name, item in details.items():
        diff = np.asarray(item["outer_fold_macro_f1_scores"]) - np.asarray(ref)
        paired[name] = {"mean_fold_diff_vs_logistic_regression": float(diff.mean()), "sd_fold_diff": float(diff.std(ddof=1)),
                        "folds_better": int((diff > 1e-12).sum()), "folds_worse": int((diff < -1e-12).sum()), "per_fold_diff": diff.tolist()}
    for r in complete:
        r.update({k: v for k, v in paired[r["model"]].items() if k != "per_fold_diff"})

    fields = ["rank_by_mean_outer_macro_f1", "model", "family", "source_run", "selected", "outer_fold_macro_f1_mean", "outer_fold_macro_f1_sd",
              *[f"fold{k}_macro_f1" for k in range(1, 6)], "oof_macro_f1", "oof_balanced_accuracy", "oof_accuracy", "oof_mcc",
              "oof_macro_ovr_roc_auc", "oof_log_loss", "oof_brier", *[f"{c}_f1" for c in classes],
              "mean_fold_diff_vs_logistic_regression", "folds_better", "folds_worse", "errors"]
    write_csv(report_dir / "model_comparison_all.csv", complete, fields)
    write_csv(report_dir / "per_class_metrics_all.csv", per_class_rows, ["model", "family", "class", "precision", "recall", "f1", "specificity", "support"])
    selection = {"rule": __doc__.split("Selection rule")[1].split("Training-set")[0].strip(), "tie_margin": TIE_MARGIN,
                 "best_mean_outer_macro_f1": best, "tied_candidates": [r["model"] for r in tied], "selected_model": selected,
                 "selected_family": chosen["family"], "selected_source_run": chosen["source_run"]}
    dump(report_dir / "model_comparison_all.json", {
        "task": "PAMR experimental source-group classification (h7/hm7/m7); NOT four-class severity",
        "classes": classes, "outer_folds": 5, "folds_identical_across_runs": True,
        "selection": selection, "models": {r["model"]: r for r in complete},
        "confusion_matrices": {n: {"labels": d["out_of_fold"]["confusion_matrix_labels"], "matrix": d["out_of_fold"]["confusion_matrix"]} for n, d in details.items()},
        "paired_fold_comparison_vs_logistic_regression": paired,
        "incomplete": [r for r in rows if r["status"] != "complete"],
        "source_runs": {"classical": str(classical), "dinov2_hybrid": str(bench)}})

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e"})
    fig, ax = plt.subplots(figsize=(9, 5.2))
    order = complete[::-1]
    ypos = np.arange(len(order))
    ax.barh(ypos, [r["outer_fold_macro_f1_mean"] for r in order], xerr=[r["outer_fold_macro_f1_sd"] for r in order], height=0.6,
            color=[FAMILY_COLOR[r["family"]] for r in order], error_kw={"ecolor": "#52514e", "elinewidth": 1, "capsize": 2})
    ax.scatter([r["oof_macro_f1"] for r in order], ypos, marker="D", s=22, color="#0b0b0b", zorder=3, label="pooled OOF macro-F1")
    ax.set_yticks(ypos, [("★ " if r["selected"] else "") + r["model"] for r in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean outer-fold macro-F1 (± SD across 5 grouped folds)")
    ax.grid(axis="x", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    handles = [Patch(color=FAMILY_COLOR[f], label=f) for f in ("handcrafted", "dinov2", "hybrid", "baseline")] + [ax.collections[0]]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    ax.set_title("PAMR h7/hm7/m7 source-group pilot — identical grouped outer folds", loc="left")
    fig.tight_layout()
    fig.savefig(report_dir / "model_comparison_all.png", dpi=160)
    plt.close(fig)

    best_of = {}
    for fam in ("handcrafted", "dinov2", "hybrid"):
        cands = [r for r in complete if r["family"] == fam]
        if cands:
            best_of[fam] = cands[0]["model"]
    show = list(dict.fromkeys([selected, *best_of.values()]))
    fig, axes = plt.subplots(1, len(show), figsize=(3.4 * len(show), 3.4))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, show):
        cm = np.asarray(details[name]["out_of_fold"]["confusion_matrix"])
        ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seqblue", ["#f4f8fd", "#86b6ef", "#2a78d6", "#0d366b"]), vmin=0, vmax=cm.sum(axis=1).max())
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="#ffffff" if cm[i, j] > cm.sum(axis=1).max() * 0.55 else "#0b0b0b")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        tag = "selected · " if name == selected else ""
        ax.set_title(f"{tag}{name}\n{details[name]['family']} · OOF macro-F1 {details[name]['out_of_fold']['macro_f1']:.3f}", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(report_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)

    # ---- refit the selected candidate exactly as run_nested_cv does (modal fold parameters, all rows)
    src_run = classical if chosen["source_run"] == "classical" else bench
    with np.load(classical / "features.npz", allow_pickle=False) as c:
        x_hand, y, groups = c["x"].astype(float), c["y"].astype(str), c["groups"].astype(str)
        sample_ids, hand_names = c["sample_ids"].astype(str).tolist(), c["feature_names"].astype(str).tolist()
    params_by_fold = details[selected]["parameters_by_fold"]
    counts = Counter(json.dumps(p, sort_keys=True, separators=(",", ":")) for p in params_by_fold)
    final_params = json.loads(sorted(counts, key=lambda k: (-counts[k], k))[0])
    uses_embedding = chosen["family"] in ("dinov2", "hybrid")
    if uses_embedding:
        status = json.loads((dino / "status.json").read_text())
        with np.load(status["embedding_cache_file"], allow_pickle=False) as e:
            emb = e["embeddings"].astype(float)
        gidx = {g: i for i, g in enumerate(sorted(set(groups)))}
        x = np.concatenate([np.array([gidx[g] for g in groups], float)[:, None], x_hand, emb], axis=1)
        spec = next(s for s in cem.candidate_specs(x_hand.shape[1]) if s.name == selected)
    else:
        x = x_hand
        spec = next(s for s in available_candidates(args.seed)[0] if s.name == selected)
    model = spec.create(final_params, args.seed).fit(x, y)
    run_model_path = src_run / "selected_pipeline.pkl"
    run_selected = runs[chosen["source_run"]]["selected_model"]
    refit_matches_run_artifact = None
    if run_selected == selected:
        with run_model_path.open("rb") as f:
            run_model = pickle.load(f)
        refit_matches_run_artifact = bool(np.allclose(run_model.predict_proba(x), model.predict_proba(x), atol=1e-10))
        if not refit_matches_run_artifact:
            raise RuntimeError("Refit model differs from the run's saved selected_pipeline.pkl")

    # ---- bundle
    (bundle / "model").mkdir(parents=True)
    (bundle / "code" / "cornea_ml").mkdir(parents=True)
    (bundle / "data").mkdir()
    (bundle / "evaluation").mkdir()
    (bundle / "sample_inputs").mkdir()
    model_path = bundle / "model" / "selected_model.pkl"
    with model_path.open("wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    for py in sorted((project / "src" / "cornea_ml").glob("*.py")):
        shutil.copy2(py, bundle / "code" / "cornea_ml" / py.name)
    shutil.copy2(HERE / "cornea_embed_models.py", bundle / "code" / "cornea_embed_models.py")
    shutil.copy2(HERE / "bundle_predict.py", bundle / "predict.py")
    if uses_embedding:
        ck = bundle / "checkpoint" / Path(args.checkpoint).name
        ck.mkdir(parents=True)
        for name in (*cem.CHECKPOINT_FILES, "checkpoint_provenance.json"):
            shutil.copy2(Path(args.checkpoint) / name, ck / name)
    shutil.copy2(classical / "training_manifest.csv", bundle / "data" / "training_manifest.csv")
    shutil.copy2(classical / "split_assignments.csv", bundle / "data" / "split_assignments.csv")
    # OOF predictions: every candidate from both runs, same row order
    oof_c = list(csv.DictReader((classical / "oof_predictions.csv").open(newline="", encoding="utf-8-sig")))
    oof_d = list(csv.DictReader((bench / "oof_predictions.csv").open(newline="", encoding="utf-8-sig")))
    merged = []
    for a, b in zip(oof_c, oof_d, strict=True):
        if a["sample_id"] != b["sample_id"]:
            raise RuntimeError("OOF row order mismatch")
        merged.append({**a, **{k: v for k, v in b.items() if k.startswith(("pred__", "prob__"))}})
    write_csv(bundle / "evaluation" / "oof_predictions_all_candidates.csv", merged)
    sel_rows = [{"sample_id": r["sample_id"], "target": r["target"], "group_id": r["group_id"], "outer_test_fold": None,
                 "predicted": r[f"pred__{selected}"], **{f"prob_{c}": r[f"prob__{selected}__{c}"] for c in classes}} for r in merged]
    fold_of = {r["sample_id"]: r["outer_test_fold"] for r in csv.DictReader((classical / "split_assignments.csv").open(newline="", encoding="utf-8-sig"))}
    for r in sel_rows:
        r["outer_test_fold"] = fold_of[r["sample_id"]]
    write_csv(bundle / "evaluation" / "oof_predictions_selected.csv", sel_rows)
    for name in ("model_comparison_all.csv", "model_comparison_all.json", "per_class_metrics_all.csv", "model_comparison_all.png", "confusion_matrices.png"):
        shutil.copy2(report_dir / name, bundle / "evaluation" / name)
    sel_detail = details[selected]
    dump(bundle / "evaluation" / "metrics_selected.json", {
        "task": "PAMR experimental source-group classification (h7/hm7/m7); NOT four-class severity",
        "selected_model": selected, "family": chosen["family"], "selection": selection,
        "outer_fold_macro_f1_scores": sel_detail["outer_fold_macro_f1_scores"], "outer_fold_macro_f1_mean": sel_detail["outer_fold_macro_f1_mean"],
        "outer_fold_macro_f1_sd": sel_detail["outer_fold_macro_f1_sd"], "parameters_by_fold": params_by_fold,
        "final_fit_parameters": final_params, "out_of_fold": sel_detail["out_of_fold"]})
    shutil.copy2(src_run / "metrics.json", bundle / "evaluation" / "source_run_metrics.json")

    class_map = {c: i for i, c in enumerate(model.classes_.tolist())}
    dump(bundle / "class_map.json", {"classes": class_map, "target": "experimental source group (PAMR/Hypo/7 day hypo folder h7, hm7, m7)",
                                     "not_severity": "These are NOT Control/Mild/Moderate/Severe damage-severity labels."})
    from cornea_ml.features import FEATURE_CONFIG
    preprocessing = {"input": "single image file; first frame; converted to RGB", "handcrafted": FEATURE_CONFIG,
                     "handcrafted_feature_schema": hand_names, "handcrafted_feature_count": len(hand_names),
                     "model_input_layout": ("[group_code placeholder (0 at inference; ignored by the model), handcrafted features, DINOv2 768-d]" if uses_embedding else "handcrafted features in schema order"),
                     "learned_preprocessing": "median imputation, standardisation, optional PCA are inside the pickled estimator, fitted on training rows only"}
    if uses_embedding:
        preprocessing["dinov2"] = {"model_id": cem.MODEL_ID, "revision": cem.REVISION, "processor": cem.PROCESSOR_POLICY, "pooling": cem.POOLING,
                                   "checkpoint_dir": f"checkpoint/{Path(args.checkpoint).name}", "device": "cpu"}
    dump(bundle / "preprocessing.json", preprocessing)
    dump(bundle / "feature_schema.json", {"features": hand_names, "preprocessing": FEATURE_CONFIG})
    versions = {d: importlib.metadata.version(d) for d in ("numpy", "scikit-learn", "scipy", "Pillow", "matplotlib")}
    if uses_embedding:
        versions |= {d: importlib.metadata.version(d) for d in ("torch", "transformers", "safetensors", "huggingface_hub")}
    req = [f"{k}=={v.split('+')[0]}" for k, v in versions.items()]
    (bundle / "requirements.txt").write_text("\n".join(req) + "\n" + ("# torch: CPU wheel from https://download.pytorch.org/whl/cpu is sufficient\n" if uses_embedding else ""), encoding="utf-8")
    dump(bundle / "config.json", {"seed": args.seed, "outer_folds": 5, "inner_folds": "up to 3, grouped, inside each outer training fold",
                                  "grouping": "exact/perceptual duplicate clusters (biological IDs unavailable)", "selection": selection,
                                  "selected_model": selected, "final_fit_parameters": final_params, "candidate_parameter_grid": [dict(p) for p in spec.parameter_grid],
                                  "uses_dinov2": uses_embedding, "hardware": "SIT sit-gpu, CPU only; CUDA unusable (driver/library mismatch)"})
    tm_hash = sha(bundle / "data" / "training_manifest.csv")
    dump(bundle / "model_manifest.json", {
        "bundle_created_utc": datetime.now(timezone.utc).isoformat(), "task": "PAMR experimental source-group classification (h7/hm7/m7)",
        "not_for": "four-class damage-severity grading; clinical use", "selected_model": selected, "family": chosen["family"],
        "model_file": "model/selected_model.pkl", "model_sha256": sha(model_path), "python_class": f"{type(model).__module__}.{type(model).__name__}",
        "training_rows": len(y), "class_counts": dict(Counter(y.tolist())), "training_manifest_sha256": tm_hash,
        "archive_sha256": json.loads((classical / "metrics.json").read_text())["run_metadata"]["archive_sha256"],
        "source_runs": {"classical": str(classical), "dinov2_hybrid": str(bench)},
        "refit_matches_source_run_artifact": refit_matches_run_artifact,
        "checkpoint": (json.loads((Path(args.checkpoint) / "checkpoint_provenance.json").read_text()) if uses_embedding else "none (handcrafted features only)"),
        "versions_at_export": versions, "python_at_export": sys.version})

    # ---- fresh-process test on real images
    smoke = sorted(Path(args.smoke_images).glob("*.jpg"))
    for p in smoke:
        shutil.copy2(p, bundle / "sample_inputs" / p.name)
    import cornea_embed_models  # noqa: F401  (ensures pickle module path is importable in-process too)
    sys.path.insert(0, str(bundle))
    bp = importlib.import_module("predict")
    expected = bp.predict_files(bundle, [bundle / "sample_inputs" / p.name for p in smoke])
    write_csv(bundle / "sample_inputs" / "expected_predictions.csv", expected)
    proc = subprocess.run([sys.executable, "-I", str(bundle / "predict.py"), "--self-test"], capture_output=True, text=True, cwd="/")
    (report_dir / "bundle_fresh_process_test_hpc.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Fresh-process self-test failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout)
    print(json.dumps({"selected": selected, "selection": selection, "bundle": str(bundle)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
