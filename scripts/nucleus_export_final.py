"""Export the model chosen by scripts/nucleus_compare.py (classical pipeline OR fine-tuned CNN) as a checksummed bundle.

    python scripts/nucleus_export_final.py --selection <compare dir>/selection.json --classical <classical run> \
        [--final-run <fine-tune final run>] --out <dir>/nucleus_final_export --version nucleus-severity-1.0.0

Task-generic (severity or condition), so the identical code path is exercised by the local smoke test on the
condition pilot and by the real severity export after the HPC run. Produces <out>/ and <out>.zip (+ .sha256), then
extracts the ZIP into a temporary folder and runs its predict.py in a fresh isolated process (export/import test).
Exit 0 only if the smoke test reproduces the recorded predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cornea_ml.nucleus import CONDITION_NOTICE, DATASETS  # noqa: E402
from cornea_ml.nucleus.augment import CANONICAL_SIZE, POLICIES  # noqa: E402
from cornea_ml.nucleus.embed import DINOV2_DIR, describe  # noqa: E402
from cornea_ml.nucleus.imaging import PREPROCESS_CONFIG  # noqa: E402
from cornea_ml.nucleus.provenance import collect as collect_provenance  # noqa: E402
from cornea_ml.nucleus.tasks import load_task  # noqa: E402

SEVERITY_NOTICE = ("Research model: four-class Nucleus endothelial damage severity (Control < Mild < Moderate < Severe) trained on "
                   "expert labels. Validation is grouped by image family/specimen as recorded; it is not a clinical device.")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def plot_cm(cm, classes, title, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(len(classes)), classes, rotation=30); ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.tight_layout(); fig.savefig(out, dpi=140); plt.close(fig)


def main() -> int:
    from nucleus_export import PREDICT_PY  # same stand-alone predict.py as the condition-pilot bundle
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", required=True)
    ap.add_argument("--classical", default=None, help="classical benchmark run dir (needed if a classical model won)")
    ap.add_argument("--final-run", default=None, help="fine-tune --final run dir (needed if a fine-tuned model won)")
    ap.add_argument("--comparison-dir", default=None, help="defaults to the folder of --selection")
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--torch-home", default=os.environ.get("TORCH_HOME", str(ROOT / "hpc_cache" / "torch")))
    args = ap.parse_args()

    sel_doc = _json(Path(args.selection))
    task_id, sel = sel_doc["task"], sel_doc["selected"]
    comp_dir = Path(args.comparison_dir or Path(args.selection).parent)
    task = load_task(task_id)
    classes = task.classes
    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "model").mkdir(parents=True)
    ev = out / "evaluation"; ev.mkdir()
    encoder, extra_reqs = None, []

    if sel["family"] == "deep_learning":
        if not args.final_run:
            raise SystemExit("a fine-tuned model was selected: pass --final-run <fine-tune final run dir>")
        fr = Path(args.final_run)
        ft_cfg = _json(fr / "config.json")
        cand = f"finetune:{ft_cfg['arch']}/{ft_cfg['head']}"
        if cand != sel["candidate"] or ft_cfg["task"] != task_id:
            raise SystemExit(f"final run {cand} ({ft_cfg['task']}) does not match the selection {sel['candidate']} ({task_id})")
        shutil.copy2(fr / "model_final.pt", out / "model" / "model_final.pt")
        model_file, kind = "model/model_final.pt", "torch_finetune"
        cv_run = next(Path(r) for r in sel_doc["runs"] if Path(r).name == sel["run"])
        summary = _json(cv_run / "summary.json")
        cv = {"outer_macro_f1_mean": summary["outer_macro_f1_mean"], "outer_macro_f1_sd": summary["outer_macro_f1_sd"],
              "outer_balanced_accuracy_mean": summary["outer_balanced_accuracy_mean"], "pooled_oof_first_repeat": summary["pooled_metrics_first_repeat"]}
        for f in ("summary.json", "oof_predictions.csv", "fold_assignments.csv", "config.json", "run_provenance.json"):
            shutil.copy2(cv_run / f, ev / f"cv_{f}")
        for f in ("final_training.json", "run_provenance.json"):
            shutil.copy2(fr / f, ev / f"final_{f}") if (fr / f).is_file() else None
        details = {"arch": ft_cfg["arch"], "head": ft_cfg["head"], "image_size": ft_cfg["image_size"],
                   "final_epochs": _json(fr / "final_training.json")["epochs"]}
        extra_reqs = ["torchvision"]
        estimator, params = f"finetune_{ft_cfg['head']}", details
    else:
        if not args.classical:
            raise SystemExit("a classical model was selected: pass --classical <classical run dir>")
        cr = Path(args.classical)
        metrics = _json(cr / "metrics.json")
        msel = metrics["selected"]
        if f"{msel['feature_set']}/{msel['model']}" != sel["candidate"]:
            raise SystemExit(f"the classical run's fitted model ({msel['feature_set']}/{msel['model']}) is not the overall selection "
                             f"({sel['candidate']}). Refit that candidate before exporting.")
        shutil.copy2(cr / "selected_pipeline.pkl", out / "model" / "selected_pipeline.pkl")
        if sha(out / "model" / "selected_pipeline.pkl") != msel["model_sha256"]:
            raise SystemExit("selected_pipeline.pkl checksum mismatch")
        model_file, kind = "model/selected_pipeline.pkl", "sklearn_pipeline"
        cv = metrics["cross_validation"]
        for f in ("metrics.json", "model_comparison.csv", "model_comparison.json", "per_class_metrics_all.csv", "oof_predictions_selected.csv",
                  "fold_assignments.csv", "run_provenance.json", "feature_schema.json"):
            if (cr / f).is_file():
                shutil.copy2(cr / f, ev / f"classical_{f}")
        enc_name = msel["feature_set"].split("+")[0] if msel["feature_set"] not in ("handcrafted", "magnification") else ""
        if enc_name == "dinov2_small":
            dst = out / "checkpoint" / DINOV2_DIR.name; dst.mkdir(parents=True)
            for f in ("config.json", "model.safetensors", "preprocessor_config.json", "README.md", "checkpoint_provenance.json"):
                if (DINOV2_DIR / f).exists():
                    shutil.copy2(DINOV2_DIR / f, dst / f)
            encoder = {"name": enc_name, "weights_file": f"checkpoint/{DINOV2_DIR.name}/model.safetensors"}
            extra_reqs = ["transformers", "safetensors"]
        elif enc_name:
            from cornea_ml.nucleus.finetune import WEIGHT_FILES
            src = Path(args.torch_home) / "hub" / "checkpoints" / WEIGHT_FILES[enc_name]
            dst = out / "checkpoint" / "torch_hub" / "checkpoints" / src.name; dst.parent.mkdir(parents=True)
            shutil.copy2(src, dst)
            encoder = {"name": enc_name, "weights_file": dst.relative_to(out).as_posix()}
            extra_reqs = ["torchvision"]
        if encoder:
            encoder["weights_sha256"] = sha(out / encoder["weights_file"]); encoder.update(describe(enc_name))
        estimator, params = msel["model"], msel["final_params"]
        names = _json(cr / "feature_schema.json")["handcrafted"] if "handcrafted" in msel["feature_set"] else []

    for f in ("model_comparison_all.csv", "model_comparison_all.json", "selection.json", "comparison.md"):
        if (comp_dir / f).is_file():
            shutil.copy2(comp_dir / f, ev / f)
    pooled = cv["pooled_oof_first_repeat"]
    plot_cm(pooled["confusion_matrix"], classes, f"Out-of-fold confusion (repeat 1): {sel['candidate']}", ev / "confusion_matrix_oof.png")
    # metrics.json keeps the schema CorneaScope's Models tab reads (same keys as the classical benchmark's metrics.json)
    cmetrics = _json(Path(args.classical) / "metrics.json") if args.classical and (Path(args.classical) / "metrics.json").is_file() else {}
    notice_txt = SEVERITY_NOTICE if task_id == "severity" else CONDITION_NOTICE
    is_classical = sel["family"] != "deep_learning"
    eval_doc = {
        "task": "Nucleus four-class severity (ordinal)" if task_id == "severity" else "Nucleus experimental-condition pilot",
        "task_id": task_id, "notice": notice_txt, "classes": classes, "n_images": len(task.rows), "class_counts": task.class_counts(),
        "selected": {"candidate": sel["candidate"], "family": sel["family"], "feature_set": sel["feature_set"], "model": sel["model"],
                     "policy": sel["policy"], "final_params": params, "selection_rule": sel["selection_rule"],
                     "tied_candidates": sel["tied_candidates"], "beats_baselines": sel.get("beats_baselines")},
        "cross_validation": cv,
        "baselines": cmetrics.get("baselines", {}),
        "validation": {**cmetrics.get("validation", {}), "grouping": "; ".join(task.notes),
                       "augmentation": ("standard8 views of outer-train images only" if is_classical
                                        else "online microscopy-safe views of training images only; epoch chosen on an inner group hold-out"),
                       "independent_test_set": None,
                       "independent_test_note": "No independent test score: no held-out specimen set exists unless recorded in the labels."},
        "training_performance": cmetrics.get("training_performance", {}) if is_classical else
                                {"note": "not computed for the fine-tuned model (training-set scores are not a generalisation estimate)"},
        "augmentation_ablation": cmetrics.get("augmentation_ablation", []) if is_classical else [],
        "oof_by_magnification": cmetrics.get("oof_by_magnification", {}) if is_classical else {},
        "independent_test_set": None,
    }
    (ev / "metrics.json").write_text(json.dumps(eval_doc, indent=2, default=float), encoding="utf-8")
    all_rows = _json(comp_dir / "model_comparison_all.json") if (comp_dir / "model_comparison_all.json").is_file() else []
    with (ev / "model_comparison.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["family", "feature_set", "model", "policy", "outer_macro_f1_mean", "outer_macro_f1_sd",
                                           "outer_balanced_accuracy_mean", "qwk", "ordinal_mae"], extrasaction="ignore")
        w.writeheader(); w.writerows(all_rows)

    code = out / "code" / "cornea_nucleus"
    shutil.copytree(ROOT / "src" / "cornea_ml", code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (out / "predict.py").write_text(PREDICT_PY, encoding="utf-8")
    import numpy, PIL, scipy, sklearn, torch
    notice = SEVERITY_NOTICE if task_id == "severity" else CONDITION_NOTICE
    prov = collect_provenance(seeds=[42, 43, 44], config={"stage": "export"})
    mm = {"module": "nucleus", "marker": "Nucleus", "model_version": args.version, "task_id": task_id,
          "task": ("four-class Nucleus damage severity (ordinal: Control < Mild < Moderate < Severe)" if task_id == "severity"
                   else "experimental-condition pilot (Control / Hypo / Hypo+Met / Met) - NOT severity"),
          "notice": notice, "not_for": ["clinical, transplantation or storage decisions", "PAMR / ZO-1 or other marker images"],
          "classes": classes, "ordinal": task_id == "severity", "model_kind": kind, "feature_set": sel["feature_set"],
          "estimator": estimator, "params": params, "model_file": model_file, "model_sha256": sha(out / model_file), "encoder": encoder,
          "handcrafted_feature_names": names if kind == "sklearn_pipeline" else [],
          "training_rows": len(task.rows), "class_counts": task.class_counts(), "groups_per_class": task.group_counts(),
          "validation_grouping": task.notes, "selection_rule": sel["selection_rule"],
          "augmentation": ("online microscopy-safe views (training only)" if kind == "torch_finetune"
                           else [s.describe() for s in POLICIES["standard8"]]),
          "random_seeds": {"cv_repeats": [42, 43, 44], "augmentation": 42},
          "dataset_manifest": prov["dataset"], "git": prov["git"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "versions_at_export": prov["software"]}
    (out / "model_manifest.json").write_text(json.dumps(mm, indent=2, default=str), encoding="utf-8")
    (out / "class_map.json").write_text(json.dumps({str(i): c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    (out / "preprocessing.json").write_text(json.dumps({**PREPROCESS_CONFIG, "canonical_size": CANONICAL_SIZE,
        "model_input": (f"DAPI plane replicated to 3 channels, {params['image_size']} px, ImageNet normalisation" if kind == "torch_finetune"
                        else (describe(encoder["name"]) if encoder else "handcrafted DAPI descriptors"))}, indent=2), encoding="utf-8")
    reqs = [f"numpy=={numpy.__version__}", f"scikit-learn=={sklearn.__version__}", f"scipy=={scipy.__version__}", f"Pillow=={PIL.__version__}",
            "joblib", f"torch=={torch.__version__.split('+')[0]}"] + extra_reqs
    if estimator == "xgboost":
        import xgboost
        reqs.append(f"xgboost=={xgboost.__version__}")
    (out / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")

    # sample inputs: one labelled original per class (functional check only; these were training images)
    sdir = out / "sample_inputs"; sdir.mkdir()
    picks = [next(r for r, y in zip(task.rows, task.y) if y == c) for c in classes if c in set(task.y)]
    for r in picks:
        shutil.copy2(DATASETS / r["relative_path"], sdir / r["filename"])
    sys.path.insert(0, str(out / "code"))
    from cornea_nucleus.nucleus.predictor import NucleusPredictor
    res = NucleusPredictor(out).predict_images([sdir / r["filename"] for r in picks], [r["filename"] for r in picks])
    label_of = dict(zip(task.ids, task.y))
    with (sdir / "expected_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["input_file", "role", "recorded_label", "predicted_class"] + [f"probability_{c}" for c in classes])
        for r, o in zip(picks, res):
            w.writerow([r["filename"], "training original (functional check, not an accuracy estimate)", label_of[r["image_id"]],
                        o["predicted_class"]] + [f"{o['probabilities'][c]:.8f}" for c in classes])

    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    pc = pooled.get("per_class", {})
    (out / "README.md").write_text(f"""# Nucleus model bundle - {args.version}

> {notice}

Task: {mm['task']}. Selected: **{sel['candidate']}** ({sel['family']}). {sel['selection_rule']}.

```bash
pip install -r requirements.txt
python predict.py --input sample_inputs --output predictions.csv
```

| cross-validation (3 x 5 stratified group folds) | value |
|---|---|
| mean outer-fold macro-F1 | {cv['outer_macro_f1_mean']:.3f} +- {cv['outer_macro_f1_sd']:.3f} |
| mean outer-fold balanced accuracy | {cv['outer_balanced_accuracy_mean']:.3f} |
| QWK (pooled, repeat 1) | {f3(pooled.get('quadratic_weighted_kappa'))} |
| ordinal MAE (pooled, repeat 1) | {f3(pooled.get('mean_absolute_ordinal_error'))} |

| class | precision | recall | F1 | n |
|---|---|---|---|---|
""" + "\n".join(f"| {c} | {f3(v.get('precision'))} | {f3(v.get('recall'))} | {f3(v.get('f1'))} | {v.get('support')} |" for c, v in pc.items())
        + f"\n\nTraining data: {len(task.rows)} originals, {task.class_counts()}; groups per class {task.group_counts()}. "
          f"Grouping: {'; '.join(task.notes)}. Evaluation files: `evaluation/`. Checksums: `SHA256SUMS.txt`.\n", encoding="utf-8")

    sums = [f"{sha(p)}  {p.relative_to(out).as_posix()}" for p in sorted(out.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"
            and "__pycache__" not in p.parts]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    zpath = out.with_suffix(".zip")
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, Path(out.name) / p.relative_to(out))
    zsha = sha(zpath)
    Path(str(zpath) + ".sha256").write_text(f"{zsha}  {zpath.name}\n", encoding="utf-8", newline="\n")  # LF: sha256sum -c

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zpath) as z:
            z.extractall(tmp)
        b = Path(tmp) / out.name
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run([sys.executable, "-I", str(b / "predict.py"), "--input", str(b / "sample_inputs"), "--output", str(b / "smoke.csv")],
                              capture_output=True, text=True, cwd=tmp, env=env, timeout=900)
        if proc.returncode != 0:
            print(proc.stderr[-3000:]); return 1
        exp = {r["input_file"]: r for r in csv.DictReader((b / "sample_inputs" / "expected_predictions.csv").open(encoding="utf-8"))}
        got = {r["input_file"]: r for r in csv.DictReader((b / "smoke.csv").open(encoding="utf-8"))}
        diff = max(abs(float(got[k][f"probability_{c}"]) - float(v[f"probability_{c}"])) for k, v in exp.items() for c in classes)
        match = all(got[k]["predicted_class"] == v["predicted_class"] for k, v in exp.items())
    result = {"bundle": str(out), "zip": str(zpath), "zip_sha256": zsha, "zip_mb": round(zpath.stat().st_size / 1e6, 1), "task": task_id,
              "model_kind": kind, "smoke_test": {"fresh_process": True, "isolated_python": True, "images": len(exp), "labels_match": match,
                                                 "max_abs_probability_diff": diff, "passed": match and diff < 1e-4}}
    (out.parent / f"{out.name}_smoke_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if result["smoke_test"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
