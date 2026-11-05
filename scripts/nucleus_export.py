"""Phase 7: export the selected Nucleus model as a self-contained, checksummed bundle + smoke test.

Usage (project root):
    .venv_app\\Scripts\\python.exe scripts/nucleus_export.py [--run runs/nucleus_condition_<stamp>]
Creates exports/nucleus_final_export/ and exports/nucleus_final_export.zip (+ .sha256), then extracts the
ZIP to a temporary folder and runs predict.py there in a fresh process (export/import consistency test).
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

from cornea_ml.nucleus import CONDITION_NOTICE, DATASETS, NUCLEUS_ROOT  # noqa: E402
from cornea_ml.nucleus.augment import CANONICAL_SIZE, POLICIES  # noqa: E402
from cornea_ml.nucleus.embed import DINOV2_DIR, describe  # noqa: E402
from cornea_ml.nucleus.imaging import PREPROCESS_CONFIG  # noqa: E402
from cornea_ml.nucleus.inventory import read_csv  # noqa: E402

EXPORT = ROOT / "exports" / "nucleus_final_export"
ZIP = ROOT / "exports" / "nucleus_final_export.zip"
MODEL_VERSION = "nucleus-condition-pilot-1.0.0"
TORCH_WEIGHTS = {"resnet18": "resnet18-f37072fd.pth", "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
                 "mobilenet_v3_large": "mobilenet_v3_large-5c1a4163.pth"}

PREDICT_PY = '''"""Stand-alone inference for the exported Nucleus bundle.

    python predict.py --input <image-or-folder> [--output predictions.csv]
Requires the packages in requirements.txt. Does not need the training repository.
"""
import argparse, csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from cornea_nucleus.nucleus.predictor import NucleusPredictor  # noqa: E402

SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="")
    a = ap.parse_args()
    src = Path(a.input)
    files = sorted(p for p in src.rglob("*") if p.suffix.lower() in SUFFIXES) if src.is_dir() else [src]
    pred = NucleusPredictor(HERE)
    rows = pred.predict_images(files, [p.name for p in files])
    classes = pred.classes
    out = [{"input_file": r["input"], "predicted_class": r["predicted_class"], "confidence": round(r["confidence"], 6),
            "uncertainty": r["uncertainty"], **{f"probability_{c}": round(r["probabilities"][c], 6) for c in classes},
            "warnings": "; ".join(r["warnings"])} for r in rows]
    if a.output:
        with open(a.output, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print(json.dumps({"task": pred.manifest["task"], "notice": pred.manifest["notice"], "predictions": out}, indent=1))

if __name__ == "__main__":
    main()
'''


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="")
    args = ap.parse_args()
    run = ROOT / (args.run or (ROOT / "runs" / "LATEST_nucleus_condition.txt").read_text(encoding="utf-8").strip())
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    sel = metrics["selected"]
    fs = sel["feature_set"]
    if EXPORT.exists():
        shutil.rmtree(EXPORT)
    (EXPORT / "model").mkdir(parents=True)
    shutil.copy2(run / "selected_pipeline.pkl", EXPORT / "model" / "selected_pipeline.pkl")
    assert sha(EXPORT / "model" / "selected_pipeline.pkl") == sel["model_sha256"]

    encoder = None
    enc_name = fs.split("+")[0] if fs != "handcrafted" else ""
    if enc_name == "dinov2_small":
        dst = EXPORT / "checkpoint" / DINOV2_DIR.name
        dst.mkdir(parents=True)
        for f in ("config.json", "model.safetensors", "preprocessor_config.json", "README.md", "checkpoint_provenance.json"):
            if (DINOV2_DIR / f).exists():
                shutil.copy2(DINOV2_DIR / f, dst / f)
        encoder = {"name": enc_name, "weights_file": f"checkpoint/{DINOV2_DIR.name}/model.safetensors"}
    elif enc_name in TORCH_WEIGHTS:
        src = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / TORCH_WEIGHTS[enc_name]
        dst = EXPORT / "checkpoint" / "torch_hub" / "checkpoints" / src.name
        dst.parent.mkdir(parents=True)
        shutil.copy2(src, dst)
        encoder = {"name": enc_name, "weights_file": dst.relative_to(EXPORT).as_posix()}
    if encoder:
        encoder["weights_sha256"] = sha(EXPORT / encoder["weights_file"])
        encoder.update(describe(enc_name))

    # code: the cornea_ml package renamed to 'cornea_nucleus' so it can never shadow the PAMR bundle's 'cornea_ml'
    code = EXPORT / "code" / "cornea_nucleus"
    shutil.copytree(ROOT / "src" / "cornea_ml", code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (EXPORT / "predict.py").write_text(PREDICT_PY, encoding="utf-8")

    # evaluation + data references
    ev = EXPORT / "evaluation"
    ev.mkdir()
    for f in ("metrics.json", "model_comparison.csv", "model_comparison.json", "per_class_metrics_all.csv", "oof_predictions_selected.csv",
              "confusion_matrix_oof.png", "model_comparison.png", "fold_assignments.csv"):
        shutil.copy2(run / f, ev / f)
    data = EXPORT / "data"
    data.mkdir()
    shutil.copy2(NUCLEUS_ROOT / "splits" / "train.csv", data / "training_manifest.csv")
    manifest_csv = NUCLEUS_ROOT / "manifests" / "nucleus_image_manifest.csv"
    feature_names = json.loads((run / "feature_schema.json").read_text(encoding="utf-8"))["handcrafted"]

    classes = metrics["classes"]
    import numpy, sklearn, torch, transformers, PIL, scipy
    mm = {
        "module": "nucleus", "marker": "Nucleus", "model_version": MODEL_VERSION,
        "task": "experimental-condition pilot (Control / Hypo / Hypo+Met / Met, 7-day series) - NOT severity",
        "not_for": ["Control/Mild/Moderate/Severe damage-severity grading", "clinical, transplantation or storage decisions", "PAMR / ZO-1 or other marker images"],
        "notice": CONDITION_NOTICE, "classes": classes, "feature_set": fs, "estimator": sel["model"], "params": sel["final_params"],
        "augmentation_policy": "standard8", "augmentation_views": [s.describe() for s in POLICIES["standard8"]],
        "model_file": "model/selected_pipeline.pkl", "model_sha256": sel["model_sha256"], "encoder": encoder,
        "handcrafted_feature_names": feature_names if "handcrafted" in fs else [],
        "training_rows": metrics["n_images"], "class_counts": metrics["class_counts"], "random_seeds": {"cv_repeats": [42, 43, 44], "augmentation": 42, "estimators": 42},
        "dataset_manifest": {"path": "datasets/Nucleus/manifests/nucleus_image_manifest.csv", "sha256": sha(manifest_csv)},
        "source_run": metrics["run_dir"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions_at_export": {"python": sys.version.split()[0], "numpy": numpy.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
                               "torch": torch.__version__, "transformers": transformers.__version__, "Pillow": PIL.__version__},
    }
    (EXPORT / "model_manifest.json").write_text(json.dumps(mm, indent=2), encoding="utf-8")
    (EXPORT / "class_map.json").write_text(json.dumps({str(i): c for i, c in enumerate(classes)}, indent=2), encoding="utf-8")
    (EXPORT / "preprocessing.json").write_text(json.dumps({**PREPROCESS_CONFIG, "canonical_size": CANONICAL_SIZE,
        "encoder": describe(enc_name) if enc_name else None,
        "input_requirements": "Nucleus (DAPI) fluorescence image, ideally a 1024x1024 RGB JPEG export with the signal in the blue channel; "
                              "other sizes are padded to square; other formats trigger a warning"}, indent=2), encoding="utf-8")
    reqs = [f"numpy=={numpy.__version__}", f"scikit-learn=={sklearn.__version__}", f"scipy=={scipy.__version__}", f"Pillow=={PIL.__version__}", "joblib"]
    if encoder:
        reqs += [f"torch=={torch.__version__.split('+')[0]}"]
        reqs += [f"transformers=={transformers.__version__}", "safetensors"] if enc_name == "dinov2_small" else ["torchvision"]
    if sel["model"] == "xgboost":
        import xgboost
        reqs.append(f"xgboost=={xgboost.__version__}")
    (EXPORT / "requirements.txt").write_text("\n".join(reqs) + "\n", encoding="utf-8")

    # sample inputs: 4 training originals (functional check) + 3 unlabelled H1 images (technical inference test)
    rows = read_csv(manifest_csv)
    train = [r for r in rows if r["model_eligible"] == "True"]
    samples = []
    for cond in classes:
        r = next(x for x in train if x["condition"] == cond)
        samples.append((r, "training original (functional check, not an accuracy estimate)"))
    h1 = [r for r in rows if r["scope"] == "primary" and "/deekshaakka/" in r["relative_path"] and r["duplicate_role"] == "representative"][:3]
    samples += [(r, "unlabelled H1 image, not used in training (technical inference test, no ground truth)") for r in h1]
    sdir = EXPORT / "sample_inputs"
    sdir.mkdir()
    for r, _ in samples:
        shutil.copy2(DATASETS / r["relative_path"], sdir / r["filename"])
    sys.path.insert(0, str(EXPORT / "code"))
    from cornea_nucleus.nucleus.predictor import NucleusPredictor
    pred = NucleusPredictor(EXPORT)
    out = pred.predict_images([sdir / r["filename"] for r, _ in samples], [r["filename"] for r, _ in samples])
    with (sdir / "expected_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["input_file", "role", "recorded_condition", "predicted_class"] + [f"probability_{c}" for c in classes])
        for (r, role), o in zip(samples, out):
            w.writerow([r["filename"], role, r["condition"], o["predicted_class"]] + [f"{o['probabilities'][c]:.8f}" for c in classes])

    cv = metrics["cross_validation"]
    (EXPORT / "README.md").write_text(f"""# Nucleus model bundle - {MODEL_VERSION}

> {CONDITION_NOTICE}

**What it predicts:** the experimental condition group (`{" / ".join(classes)}`) that a Nucleus (DAPI) image most resembles.
**What it does not predict:** Control / Mild / Moderate / Severe damage severity. No expert severity labels exist yet.

## Use

```bash
pip install -r requirements.txt
python predict.py --input sample_inputs --output predictions.csv
```

`predict.py` adds `code/` to the import path and loads `model/selected_pipeline.pkl` after checking its SHA-256
(and the encoder weights' SHA-256) against `model_manifest.json`. It refuses any manifest that is not a Nucleus bundle.

## Model

- Features: `{fs}` ({describe(enc_name)['output'] if enc_name else 'handcrafted DAPI descriptors'})
- Estimator: `{sel['model']}` with `{json.dumps(sel['final_params'])}`, fitted on {metrics['n_images']} originals + 8 augmented views each
- Selection: {sel['selection_rule']}

## Validation (3 x 5-fold stratified group CV, augmentation only inside training folds)

| | value |
|---|---|
| mean outer-fold macro-F1 | {cv['outer_macro_f1_mean']:.3f} +- {cv['outer_macro_f1_sd']:.3f} |
| mean outer-fold balanced accuracy | {cv['outer_balanced_accuracy_mean']:.3f} |
| pooled OOF macro-F1 (mean of 3 repeats) | {cv['pooled_oof_macro_f1_mean_over_repeats']:.3f} |
| majority baseline macro-F1 | {metrics['baselines']['majority']['outer_macro_f1_mean']:.3f} |
| magnification-only baseline macro-F1 | {metrics['baselines']['magnification_only']['outer_macro_f1_mean']:.3f} |
| independent test set | none (no specimen IDs; each condition imaged in its own session) |

See `evaluation/` for every candidate, fold scores, OOF predictions and the confusion matrix, and `MODEL_CARD.md`
for limitations. `sample_inputs/expected_predictions.csv` holds reference outputs: the training images are a
functional check only; the H1 images are a technical inference test with no ground truth.
""", encoding="utf-8")
    card = NUCLEUS_ROOT / "reports" / "nucleus_model_card.md"
    if card.exists():
        shutil.copy2(card, EXPORT / "MODEL_CARD.md")

    sums = [f"{sha(p)}  {p.relative_to(EXPORT).as_posix()}" for p in sorted(EXPORT.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (EXPORT / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    if ZIP.exists():
        ZIP.unlink()
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(EXPORT.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, Path("nucleus_final_export") / p.relative_to(EXPORT))
    zsha = sha(ZIP)
    ZIP.with_suffix(".zip.sha256").write_text(f"{zsha}  {ZIP.name}\n", encoding="utf-8")

    # ---- fresh-process smoke test from the extracted ZIP
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(tmp)
        b = Path(tmp) / "nucleus_final_export"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run([sys.executable, "-I", str(b / "predict.py"), "--input", str(b / "sample_inputs"), "--output", str(b / "smoke.csv")],
                              capture_output=True, text=True, cwd=tmp, env=env, timeout=600)
        if proc.returncode != 0:
            print(proc.stderr[-3000:])
            raise SystemExit("smoke test failed")
        expected = {r["input_file"]: r for r in csv.DictReader((b / "sample_inputs" / "expected_predictions.csv").open(encoding="utf-8"))}
        got = {r["input_file"]: r for r in csv.DictReader((b / "smoke.csv").open(encoding="utf-8"))}
        max_diff = max(abs(float(got[k][f"probability_{c}"]) - float(v[f"probability_{c}"])) for k, v in expected.items() for c in classes)
        labels_match = all(got[k]["predicted_class"] == v["predicted_class"] for k, v in expected.items())
    result = {"zip": ZIP.relative_to(ROOT).as_posix(), "zip_sha256": zsha, "zip_mb": round(ZIP.stat().st_size / 1e6, 1),
              "smoke_test": {"fresh_process": True, "isolated_python (-I)": True, "images": len(expected), "labels_match": labels_match,
                             "max_abs_probability_diff": max_diff, "passed": labels_match and max_diff < 1e-5}}
    (ROOT / "reports" / "nucleus_export_smoke_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0 if result["smoke_test"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
