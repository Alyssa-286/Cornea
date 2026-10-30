from __future__ import annotations

import json
import pickle

import numpy as np
import pytest

from cornea_ml.evaluate import run_nested_cv, stratified_group_folds
from cornea_ml.models import CandidateSpec


def _fixture():
    rng = np.random.default_rng(123)
    labels = np.array(["h7"] * 6 + ["hm7"] * 6 + ["m7"] * 6)
    centers = {"h7": -1.0, "hm7": 0.0, "m7": 1.0}
    x = np.stack([rng.normal(centers[label], 0.4, 8) for label in labels])
    groups = np.array([f"group-{i}" for i in range(len(labels))])
    return x, labels, groups


def test_group_stratified_splits_never_overlap_groups():
    _, y, groups = _fixture()
    folds = stratified_group_folds(y, groups, n_splits=3, seed=9)
    for train, test in folds:
        assert set(groups[train]).isdisjoint(set(groups[test]))
        assert set(y[train]) == {"h7", "hm7", "m7"}
        assert set(y[test]) == {"h7", "hm7", "m7"}


def test_nested_training_save_load_and_partial_resume(tmp_path):
    x, y, groups = _fixture()
    candidates = [
        CandidateSpec("majority_baseline", ({},), "numpy"),
        CandidateSpec("numpy_logistic", ({"inverse_regularization": 0.5},), "numpy"),
    ]
    run = tmp_path / "synthetic-smoke"
    metadata = {"feature_names": [f"x{i}" for i in range(x.shape[1])], "test_fixture": True}
    result = run_nested_cv(x, y, groups, candidates, run, requested_splits=3, requested_inner_splits=2, seed=123, run_metadata=metadata)
    assert result["selected_model"] in {"majority_baseline", "numpy_logistic"}
    with (run / "selected_pipeline.pkl").open("rb") as handle:
        model = pickle.load(handle)
    first = model.predict_proba(x)
    second = model.predict_proba(x)
    assert np.allclose(first, second)
    assert (run / "oof_predictions.csv").exists()
    assert (run / "model_comparison.csv").exists()

    progress_path = run / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    removed_key = next(iter(progress["completed"]))
    del progress["completed"][removed_key]
    progress_path.write_text(json.dumps(progress), encoding="utf-8")
    resumed = run_nested_cv(x, y, groups, candidates, run, requested_splits=3, requested_inner_splits=2, seed=123, resume=True, run_metadata=metadata)
    assert resumed["metrics"]["confusion_matrix"] == result["metrics"]["confusion_matrix"]
    completed = json.loads(progress_path.read_text(encoding="utf-8"))["completed"]
    assert len(completed) == len(candidates) * 3
    with pytest.raises(ValueError, match="Resume refused"):
        run_nested_cv(x + 1, y, groups, candidates, run, requested_splits=3, requested_inner_splits=2, seed=123, resume=True, run_metadata=metadata)
