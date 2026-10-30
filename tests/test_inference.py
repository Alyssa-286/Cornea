from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from cornea_ml.features import extract_features, feature_matrix
from cornea_ml.models import NumpyPipeline


def test_saved_pipeline_predicts_in_fresh_process(tmp_path):
    images = [
        Image.new("RGB", (40, 40), color=(240, 20, 20)),
        Image.new("RGB", (40, 40), color=(20, 240, 20)),
        Image.new("RGB", (40, 40), color=(20, 20, 240)),
    ]
    rows = [extract_features(image)[0] for image in images]
    x, names = feature_matrix(rows)
    model = NumpyPipeline("numpy_logistic", {"inverse_regularization": 1.0, "max_iter": 250}).fit(x, np.array(["h7", "hm7", "m7"]))
    model_path = tmp_path / "selected_pipeline.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(model, handle)
    (tmp_path / "feature_schema.json").write_text(json.dumps({"features": names}), encoding="utf-8")
    image_path = tmp_path / "sample.png"
    images[0].save(image_path)
    output_path = tmp_path / "predictions.csv"
    project_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root / "src")
    subprocess.run([
        sys.executable, str(project_root / "scripts" / "predict.py"),
        "--model", str(model_path), "--input", str(image_path), "--output", str(output_path),
    ], check=True, cwd=project_root, env=env, capture_output=True, text=True)
    import csv
    with output_path.open(newline="", encoding="utf-8-sig") as handle:
        result = next(csv.DictReader(handle))
    assert result["predicted_label"] in {"h7", "hm7", "m7"}
    probabilities = [float(result[f"probability__{label}"]) for label in ("h7", "hm7", "m7")]
    assert np.isclose(sum(probabilities), 1.0)
