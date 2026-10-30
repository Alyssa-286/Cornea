#!/usr/bin/env python3
"""Portable inference for the PAMR experimental source-group pilot (h7 / hm7 / m7).

NOT a damage-severity classifier. Predicts which of three experimental source groups an
image most resembles, using only image content.

  python predict.py --input IMAGE_OR_DIR --output predictions.csv
  python predict.py --self-test          # re-predicts sample_inputs/ and compares to expected_predictions.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE / "code"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp", ".webp"}
_CACHE: dict = {}


def _load(bundle: Path):
    key = str(bundle)
    if key not in _CACHE:
        manifest = json.loads((bundle / "model_manifest.json").read_text(encoding="utf-8"))
        model_path = bundle / manifest["model_file"]
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != manifest["model_sha256"]:
            raise RuntimeError(f"Model file hash mismatch: {digest} != {manifest['model_sha256']}")
        with model_path.open("rb") as handle:
            model = pickle.load(handle)
        prep = json.loads((bundle / "preprocessing.json").read_text(encoding="utf-8"))
        embedder = None
        if "dinov2" in prep:
            from cornea_embed_models import DinoV2Embedder
            embedder = DinoV2Embedder(bundle / prep["dinov2"]["checkpoint_dir"])
        _CACHE[key] = (model, prep, embedder)
    return _CACHE[key]


def _open(path: Path) -> Image.Image:
    with Image.open(path) as image:
        image.seek(0)
        return image.convert("RGB").copy()


def predict_files(bundle: Path, paths: list[Path], batch_size: int = 16) -> list[dict]:
    from cornea_ml.features import extract_features, feature_matrix
    model, prep, embedder = _load(Path(bundle))
    rows = []
    for start in range(0, len(paths), batch_size):
        chunk = [Path(p) for p in paths[start:start + batch_size]]
        images = [_open(p) for p in chunk]
        hand, _ = feature_matrix([extract_features(im)[0] for im in images], prep["handcrafted_feature_schema"])
        if embedder is not None:
            x = np.concatenate([np.zeros((len(chunk), 1)), hand, embedder.embed(images).astype(float)], axis=1)
        else:
            x = hand
        probabilities = model.predict_proba(x)
        classes = [str(c) for c in model.classes_]
        for i, path in enumerate(chunk):
            row = {"input_file": path.name, "predicted_source_group": classes[int(np.argmax(probabilities[i]))]}
            row.update({f"probability_{c}": float(probabilities[i, j]) for j, c in enumerate(classes)})
            rows.append(row)
    return rows


def _collect(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _write(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_test(bundle: Path) -> int:
    expected = list(csv.DictReader((bundle / "sample_inputs" / "expected_predictions.csv").open(newline="", encoding="utf-8")))
    rows = predict_files(bundle, [bundle / "sample_inputs" / r["input_file"] for r in expected])
    worst = 0.0
    for exp, got in zip(expected, rows, strict=True):
        if exp["predicted_source_group"] != got["predicted_source_group"]:
            print(f"FAIL label {exp['input_file']}: {got['predicted_source_group']} != {exp['predicted_source_group']}")
            return 1
        probs = np.array([got[k] for k in got if k.startswith("probability_")])
        if not np.isfinite(probs).all() or abs(probs.sum() - 1) > 1e-6:
            print(f"FAIL probabilities {exp['input_file']}: {probs}")
            return 1
        worst = max(worst, max(abs(float(exp[k]) - float(got[k])) for k in got if k.startswith("probability_")))
    tolerance = 1e-4
    status = "passed" if worst <= tolerance else "failed"
    print(json.dumps({"self_test": status, "images": len(rows), "max_abs_probability_diff": worst, "tolerance": tolerance,
                      "python": sys.version.split()[0], "predictions": [(r["input_file"], r["predicted_source_group"]) for r in rows]}, indent=2))
    return 0 if status == "passed" else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input")
    ap.add_argument("--output")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test(BUNDLE)
    if not args.input or not args.output:
        ap.error("--input and --output are required unless --self-test is given")
    paths = _collect(Path(args.input))
    if not paths:
        raise SystemExit("No supported images found.")
    rows = predict_files(BUNDLE, paths)
    _write(rows, Path(args.output))
    print(f"Wrote {len(rows)} predictions to {Path(args.output).resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
