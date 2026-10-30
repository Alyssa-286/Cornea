"""Real exported-model inference, missing-model fallback, severity gating and annotation workflow."""

import csv
import hashlib
import io
from pathlib import Path

import pytest

from conftest import client_for, make_config
from corneascope_server import SEVERITY_UNAVAILABLE, SOURCE_GROUP_NOTICE
from corneascope_server.config import PROJECT_ROOT

BUNDLE = PROJECT_ROOT / "exports" / "_verify_extract" / "cornea_hpc_pilot_export"
needs_bundle = pytest.mark.skipif(not (BUNDLE / "model_manifest.json").is_file(), reason="exported bundle not extracted")


@pytest.fixture(scope="module")
def model_client(tmp_path_factory):
    cfg = make_config(tmp_path_factory.mktemp("model"))
    with client_for(cfg, "operator") as c:
        yield c


@needs_bundle
def test_real_model_loads_and_matches_recorded_predictions(model_client):
    status = model_client.post("/api/ai/load").json()
    assert status["state"] == "ready", status["error"]
    assert status["selected_model"] == "dinov2_linear_svm"
    assert status["classes"] == ["h7", "hm7", "m7"]
    assert abs(status["metrics"]["outer_fold_macro_f1_mean"] - 0.762) < 0.001
    samples = model_client.get("/api/ai/samples").json()
    assert len(samples) == 6
    result = model_client.post("/api/ai/predict-samples", json={"names": [s["name"] for s in samples]}).json()
    expected = {r["input_file"]: r for r in csv.DictReader((BUNDLE / "sample_inputs" / "expected_predictions.csv").open())}
    assert result["notice"] == SOURCE_GROUP_NOTICE
    for row in result["predictions"]:
        exp = expected[row["input_file"]]
        assert row["predicted_source_group"] == exp["predicted_source_group"]
        for c in ("h7", "hm7", "m7"):
            assert abs(row["probabilities"][c] - float(exp[f"probability_{c}"])) < 1e-4
        assert abs(sum(row["probabilities"].values()) - 1) < 1e-6
        assert set(row["probabilities"]) == {"h7", "hm7", "m7"}  # never severity classes


@needs_bundle
def test_upload_prediction_and_bad_file(model_client):
    data = (BUNDLE / "sample_inputs" / "m7_01_c645f37741c8343b.jpg").read_bytes()
    r = model_client.post("/api/ai/predict", files=[("files", ("my image.jpg", data, "image/jpeg"))])
    assert r.status_code == 200, r.text
    row = r.json()["predictions"][0]
    assert row["predicted_source_group"] == "m7" and row["input_file"] == "my image.jpg"
    assert row["sha256"] == hashlib.sha256(data).hexdigest()
    bad = model_client.post("/api/ai/predict", files=[("files", ("notes.txt", b"hello", "text/plain"))])
    assert bad.status_code == 400 and "Unsupported" in bad.json()["detail"]
    corrupt = model_client.post("/api/ai/predict", files=[("files", ("x.jpg", b"not an image", "image/jpeg"))])
    assert corrupt.status_code == 400


@needs_bundle
def test_folder_prediction_is_confined_to_project(model_client):
    r = model_client.post("/api/ai/predict-folder", json={"folder": "exports/_verify_extract/cornea_hpc_pilot_export/sample_inputs"})
    assert r.status_code == 200 and r.json()["images"] == 6
    assert model_client.post("/api/ai/predict-folder", json={"folder": "../.."}).status_code == 400


def test_missing_model_fallback(tmp_path):
    cfg = make_config(tmp_path, bundle_dirs_override=(tmp_path / "nope",), export_zip_override=tmp_path / "missing.zip")
    with client_for(cfg, "operator") as c:
        status = c.post("/api/ai/load").json()
        assert status["state"] == "error" and "No exported model found" in status["error"]
        assert str(tmp_path) not in status["error"]
        r = c.post("/api/ai/predict-samples", json={"names": ["h7_01_4fbc39c3c409ecf7.jpg"]})
        assert r.status_code == 503 and "Model unavailable" in r.json()["detail"]
        # the rest of the app still works without the model
        assert c.get("/api/dashboard").status_code == 200


# ---------------------------------------------------------------- severity gating & annotations
def test_severity_prediction_gated(admin_client):
    gate = admin_client.get("/api/severity/model").json()
    assert gate["available"] is False and gate["message"] == SEVERITY_UNAVAILABLE
    r = admin_client.post("/api/severity/predict")
    assert r.status_code == 409


def test_fake_severity_run_with_group_labels_is_rejected(tmp_path):
    import json
    from corneascope_server.ai import _corneascope
    _, _, _, severity = _corneascope()
    run = tmp_path / "severity_fake"
    run.mkdir()
    (run / "model_manifest.json").write_text(json.dumps({"task": "severity", "class_map": {"h7": 0, "hm7": 1, "m7": 2},
                                                         "model_file": "m.pkl", "model_sha256": "x"}))
    candidate = severity.validate_severity_run(run)
    assert not candidate.valid and any("class map" in r for r in candidate.reasons)


def _pamr_ref(client):
    images = client.get("/api/severity/images", params={"marker": "PAMR", "source": "archive"}).json()
    assert images, "audited PAMR archive images expected"
    return images[0]["ref"]


def test_annotation_requires_explicit_label_and_valid_marker(admin_client):
    c = admin_client
    ref = _pamr_ref(c)
    base = {"image_ref": ref, "sample_id": "S-001", "marker": "PAMR"}
    assert c.post("/api/severity/annotations", json=base).status_code == 400  # no label
    assert c.post("/api/severity/annotations", json={**base, "severity_label": "h7"}).status_code == 400
    assert c.post("/api/severity/annotations", json={**base, "marker": "ZO-1", "severity_label": "Mild"}).status_code == 400
    nucleus = c.get("/api/severity/images", params={"marker": "Nucleus"}).json()
    if nucleus:
        r = c.post("/api/severity/annotations", json={**base, "image_ref": nucleus[0]["ref"], "severity_label": "Control"})
        assert r.status_code == 400 and "Nucleus" in r.json()["detail"]
    ok = c.post("/api/severity/annotations", json={**base, "severity_label": "Mild", "animal_donor_id": "PIG-1",
                                                     "specimen_id": "C-1", "field_of_view_id": "F1", "annotator": "EXP-A"})
    assert ok.status_code == 200, ok.text
    ann = ok.json()
    edited = c.patch(f"/api/severity/annotations/{ann['id']}", json={"severity_label": "Moderate"}).json()
    assert edited["revision"] == 2 and edited["severity_label"] == "Moderate"
    actions = [a["action"] for a in c.get("/api/audit", params={"entity": "severity_annotation"}).json()]
    assert actions[:2] == ["annotation.update", "annotation.create"]


def test_readiness_and_export_never_touch_manifest(admin_client, config):
    c = admin_client
    template = PROJECT_ROOT / "manifests" / "severity_labels_template.csv"
    before = hashlib.sha256(template.read_bytes()).hexdigest() if template.exists() else None
    ref = _pamr_ref(c)
    for i in range(2):
        c.post("/api/severity/annotations", json={"image_ref": ref, "sample_id": f"S-{i}", "marker": "PAMR",
                                                  "severity_label": ["Mild", "Severe"][i]})
    ready = c.get("/api/severity/readiness", params={"marker": "PAMR"}).json()
    assert ready["ready_for_training"] is False
    assert ready["eligible_images"] >= 64 and ready["missing_labels"] >= 63
    statuses = {ch["requirement"]: ch["status"] for ch in ready["checks"]}
    assert statuses["No conflicting labels (same image or audited duplicate cluster)"] == "fail"
    assert statuses["Specimen identifiers recorded"] == "fail"
    export = c.get("/api/severity/export.csv", params={"marker": "PAMR"})
    rows = list(csv.DictReader(io.StringIO(export.text)))
    assert len(rows) == 2 and {r["severity_label"] for r in rows} == {"Mild", "Severe"}
    assert list(config.exports_dir.glob("severity_training_manifest_PAMR_*.csv"))
    after = hashlib.sha256(template.read_bytes()).hexdigest() if template.exists() else None
    assert before == after


def test_results_render_only_recorded_metrics(admin_client):
    data = admin_client.get("/api/results").json()
    assert data["available"] and data["selected"] == "dinov2_linear_svm"
    by_name = {m["model"]: m for m in data["models"]}
    for name in ("dinov2_linear_svm", "dinov2_rbf_svm", "dinov2_logistic_regression", "hybrid_a_concat_pca_logistic",
                 "hybrid_b_oof_probability_fusion", "hybrid_c_oof_stacking", "majority_baseline", "logistic_regression"):
        assert name in by_name
    sel = by_name["dinov2_linear_svm"]
    assert round(sel["outer_fold_macro_f1_mean"], 3) == 0.762 and round(sel["oof_macro_f1"], 3) == 0.765
    assert round(sel["oof_balanced_accuracy"], 3) == 0.756
    assert sel["confusion"]["matrix"] == [[13, 2, 0], [2, 6, 6], [0, 1, 34]]
    assert data["erratum_present"]
    names = {f["name"] for f in data["files"]}
    assert "RESULTS_FOR_PROFESSOR.md" in names
    assert admin_client.get("/api/results/files/RESULTS_FOR_PROFESSOR.md").status_code == 200
    assert admin_client.get("/api/results/files/..%2F..%2FREADME.md").status_code == 404
