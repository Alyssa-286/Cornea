"""Fresh-process inference entry point for a saved group-pilot pipeline."""

from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .features import extract_features, feature_matrix

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".gif", ".bmp", ".webp"}


def predict_paths(model_path: str | Path, paths: list[str | Path], output_csv: str | Path) -> list[dict[str, Any]]:
    model_path = Path(model_path)
    with model_path.open("rb") as handle:
        model = pickle.load(handle)
    feature_names = json_feature_schema(model_path.parent / "feature_schema.json")
    rows = []
    names = []
    for path in paths:
        path = Path(path)
        with Image.open(path) as image:
            image.seek(0)
            image = image.convert("RGB").copy()
        features, _quality = extract_features(image)
        rows.append(features)
        names.append(str(path.resolve()))
    x, _ = feature_matrix(rows, feature_names)
    probs = model.predict_proba(x)
    predicted = model.predict(x)
    output_rows = []
    classes = [str(value) for value in model.classes_]
    for i, name in enumerate(names):
        row: dict[str, Any] = {"input_path": name, "predicted_label": str(predicted[i])}
        for j, cls in enumerate(classes):
            row[f"probability__{cls}"] = float(probs[i, j])
        output_rows.append(row)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()) if output_rows else ["input_path", "predicted_label"])
        writer.writeheader()
        writer.writerows(output_rows)
    return output_rows


def json_feature_schema(path: Path) -> list[str]:
    import json
    if not path.exists():
        raise FileNotFoundError(f"Feature schema is required beside the model: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    names = payload.get("features", [])
    if not names:
        raise ValueError(f"No feature names were saved in {path}")
    return names


def collect_paths(source: str | Path) -> list[Path]:
    source = Path(source)
    if source.is_file():
        if source.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image file: {source}")
        return [source]
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict folder group from PAMR image content using a saved pilot model.")
    parser.add_argument("--model", required=True, help="Path to a run's selected_pipeline.pkl")
    parser.add_argument("--input", required=True, help="Single image or directory")
    parser.add_argument("--output", required=True, help="Output CSV path")
    args = parser.parse_args(argv)
    paths = collect_paths(args.input)
    if not paths:
        raise SystemExit("No supported images found.")
    rows = predict_paths(args.model, paths, args.output)
    print(f"Wrote {len(rows)} predictions to {Path(args.output).resolve()}")
    return 0
