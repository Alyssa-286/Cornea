"""Nucleus module API: dataset/audit/augmentation views, isolated model inference, severity gating, annotation."""

import csv
import io

import pytest
from PIL import Image

from conftest import client_for, make_config
from corneascope_server.config import PROJECT_ROOT

NUC_BUNDLE = PROJECT_ROOT / "exports" / "nucleus_final_export"
PAMR_BUNDLE = PROJECT_ROOT / "exports" / "_verify_extract" / "cornea_hpc_pilot_export"
needs_nuc = pytest.mark.skipif(not (NUC_BUNDLE / "model_manifest.json").is_file(), reason="Nucleus bundle not exported")
needs_both = pytest.mark.skipif(not ((NUC_BUNDLE / "model_manifest.json").is_file() and (PAMR_BUNDLE / "model_manifest.json").is_file()),
                                reason="both bundles required")


@pytest.fixture(scope="module")
def op(tmp_path_factory):
    with client_for(make_config(tmp_path_factory.mktemp("nuc")), "operator") as c:
        yield c


def test_overview_and_dataset_counts(op):
    o = op.get("/api/nucleus/overview").json()
    assert o["available"]
    s = o["summary"]
    assert s["deekshaakka_files"] == 25 and s["deekshaakka_unique"] == 17
    assert s["verified_severity_labels"] == 0
    assert o["severity_readiness"]["ready_for_training"] is False


def test_images_thumb_preprocessing_and_confinement(op):
    imgs = op.get("/api/nucleus/images").json()
    assert imgs and all(i["scope"] == "primary" for i in imgs)
    assert not any(i["relative_path"].lower().startswith("pamr") for i in imgs)
    first = imgs[0]["image_id"]
    r = op.get(f"/api/nucleus/images/{first}/thumb?size=128")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    r = op.get(f"/api/nucleus/images/{first}/preprocessing.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert op.get("/api/nucleus/images/../../etc/thumb").status_code == 404
    assert op.get("/api/nucleus/images/doesnotexist/thumb").status_code == 404


def test_augmentation_views_and_report_allowlist(op):
    a = op.get("/api/nucleus/augmentation").json()
    assert a["total_files"] > 0 and a["parents"]
    v = a["parents"][0]["views"][0]
    assert op.get(f"/api/nucleus/augmentation/{v['index']}/thumb").status_code == 200
    assert op.get("/api/nucleus/augmentation/999999/thumb").status_code == 404
    assert op.get("/api/nucleus/files/nucleus_image_manifest.csv").status_code == 200
    assert op.get("/api/nucleus/files/..%2F..%2Fwebapp%2Fbackend%2F.env").status_code == 404


def test_severity_prediction_always_gated(op):
    r = op.post("/api/nucleus/severity/predict")
    assert r.status_code == 409


def test_annotation_validation_and_readiness(op):
    imgs = [i for i in op.get("/api/nucleus/images").json() if i["duplicate_role"] == "representative"]
    dup = next(i for i in op.get("/api/nucleus/images").json() if i["duplicate_role"] != "representative")
    target = imgs[0]["image_id"]
    assert op.post("/api/nucleus/annotations", json={"image_id": target, "severity_label": ""}).status_code == 400
    assert op.post("/api/nucleus/annotations", json={"image_id": target, "severity_label": "h7"}).status_code == 400
    assert op.post("/api/nucleus/annotations", json={"image_id": dup["image_id"], "severity_label": "Mild"}).status_code == 400
    r = op.post("/api/nucleus/annotations", json={"image_id": target, "severity_label": "Mild", "confidence": "high"})
    assert r.status_code == 200 and r.json()["revision"] == 1
    r = op.post("/api/nucleus/annotations", json={"image_id": target, "severity_label": "Moderate"})
    assert r.json()["revision"] == 2 and r.json()["severity_label"] == "Moderate"
    ready = op.get("/api/nucleus/readiness").json()
    assert ready["annotated"] == 1 and ready["ready_for_training"] is False
    exp = op.get("/api/nucleus/labels/export.csv")
    rows = list(csv.DictReader(io.StringIO(exp.text)))
    assert [r for r in rows if r["image_id"] == target][0]["severity_label"] == "Moderate"
    assert op.delete(f"/api/nucleus/annotations/{target}").json()["ok"]
    audit = op.get("/api/audit?action=nucleus.").json()
    assert {"nucleus.annotate", "nucleus.annotation_delete", "nucleus.labels_export"} <= {a["action"] for a in audit}


def test_viewer_cannot_annotate_or_predict(tmp_path):
    with client_for(make_config(tmp_path), "viewer") as v:
        assert v.post("/api/nucleus/annotations", json={"image_id": "x", "severity_label": "Mild"}).status_code == 403
        assert v.post("/api/nucleus/predict-dataset", json={"image_ids": ["x"]}).status_code == 403


def test_missing_bundle_returns_503_and_app_keeps_working(tmp_path):
    cfg = make_config(tmp_path, nucleus_bundle_override=tmp_path / "nope")
    with client_for(cfg, "operator") as c:
        imgs = c.get("/api/nucleus/images").json()
        r = c.post("/api/nucleus/predict-dataset", json={"image_ids": [imgs[0]["image_id"]]})
        assert r.status_code == 503
        assert c.get("/api/nucleus/model").json()["bundle_present"] is False
        assert c.get("/api/units").status_code == 200  # storage monitoring unaffected


@needs_nuc
def test_nucleus_inference_dataset_and_upload(op):
    st = op.post("/api/nucleus/model/load").json()
    assert st["state"] == "ready", st["error"]
    assert st["classes"] == ["Control", "Hypo", "Hypo+Met", "Met"]
    expected = {r["input_file"]: r for r in csv.DictReader((NUC_BUNDLE / "sample_inputs" / "expected_predictions.csv").open(encoding="utf-8"))}
    import hashlib
    # match by content hash: filenames are NOT unique across condition folders
    by_sha = {i["sha256"]: i for i in op.get("/api/nucleus/images").json() if i["duplicate_role"] == "representative"}
    sha_of = {n: hashlib.sha256((NUC_BUNDLE / "sample_inputs" / n).read_bytes()).hexdigest() for n in expected}
    names = [n for n in expected if sha_of[n] in by_sha]
    ids = [by_sha[sha_of[n]]["image_id"] for n in names]
    assert len(ids) == len(expected)
    batch = op.post("/api/nucleus/predict-dataset", json={"image_ids": ids}).json()
    assert batch["images"] == len(ids) and "NOT a damage-severity grade" in batch["notice"]
    for name, p in zip(names, batch["predictions"]):
        exp = expected[name]
        assert p["predicted_class"] == exp["predicted_class"]
        assert abs(sum(p["probabilities"].values()) - 1) < 1e-6
        for c, v in p["probabilities"].items():  # 1e-4: same tolerance as the PAMR bundle test (CPU float drift across processes)
            assert abs(v - float(exp[f"probability_{c}"])) < 1e-4
    blob = (NUC_BUNDLE / "sample_inputs" / next(iter(expected))).read_bytes()
    up = op.post("/api/nucleus/predict", files=[("files", ("a.jpg", blob, "image/jpeg"))]).json()
    assert up["predictions"][0]["predicted_class"] == expected[next(iter(expected))]["predicted_class"]
    bad = op.post("/api/nucleus/predict", files=[("files", ("x.jpg", b"not an image", "image/jpeg"))])
    assert bad.status_code == 400
    buf = io.BytesIO(); Image.new("RGB", (300, 200), (200, 10, 0)).save(buf, "PNG")
    warn = op.post("/api/nucleus/predict", files=[("files", ("red.png", buf.getvalue(), "image/png"))]).json()
    assert any("non-standard" in w for w in warn["predictions"][0]["warnings"])
    hist = op.get("/api/nucleus/history").json()
    assert len(hist) >= len(ids) + 2


@needs_both
def test_pamr_and_nucleus_models_coexist_in_one_process(tmp_path):
    """The Nucleus bundle ships code as 'cornea_nucleus' so it cannot shadow PAMR's 'cornea_ml' (and vice versa)."""
    with client_for(make_config(tmp_path), "operator") as c:
        assert c.post("/api/nucleus/model/load").json()["state"] == "ready"
        pamr = c.post("/api/ai/load").json()
        assert pamr["state"] == "ready", pamr["error"]
        samples = c.get("/api/ai/samples").json()
        res = c.post("/api/ai/predict-samples", json={"names": [s["name"] for s in samples]}).json()
        expected = {r["input_file"]: r for r in csv.DictReader((PAMR_BUNDLE / "sample_inputs" / "expected_predictions.csv").open())}
        for row in res["predictions"]:
            assert row["predicted_source_group"] == expected[row["input_file"]]["predicted_source_group"]
        nuc = c.get("/api/nucleus/model").json()
        assert nuc["classes"] != pamr["classes"]
