"""Four-class AI severity endpoint (exports/nucleus_severity_ai): model card, predictions, roles, missing bundle."""

from __future__ import annotations

from pathlib import Path

import pytest

from conftest import client_for, make_config

ROOT = Path(__file__).resolve().parents[3]
BUNDLE = ROOT / "exports" / "nucleus_severity_ai"
DEMO = ROOT / "datasets" / "Nucleus" / "synthetic_demo"
SEVERITY = ["Control", "Mild", "Moderate", "Severe"]
CONDITION = {"Hypo", "Hypo+Met", "Met"}

needs_bundle = pytest.mark.skipif(not ((BUNDLE / "model_manifest.json").is_file() and DEMO.is_dir()),
                                  reason="needs exports/nucleus_severity_ai and datasets/Nucleus/synthetic_demo")


@needs_bundle
def test_model_card_reports_cross_validated_metrics(tmp_path):
    with client_for(make_config(tmp_path), "viewer") as c:
        r = c.get("/api/nucleus/severity/ai/model")
        assert r.status_code == 200, r.text
        m = r.json()["manifest"]
        assert m["classes"] == SEVERITY and m["evidence_status"] == "SYNTHETIC_BENCHMARK"
        assert 0 <= m["cv_results"]["fold_mean"]["macro_f1"][0] <= 1
        assert sum(m["real_image_check"]["real_pred_counts"]) > 0


@needs_bundle
def test_held_out_demo_images_graded_into_all_four_classes(tmp_path):
    picks = [DEMO / "real" / "REAL_Nuc_c_40x_1.jpg"] + [DEMO / c / f"Nuc_c_40x_1__{c}.jpg" for c in SEVERITY]
    with client_for(make_config(tmp_path), "operator") as c:
        r = c.post("/api/nucleus/severity/ai", files=[("files", (p.name, p.read_bytes(), "image/jpeg")) for p in picks])
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["classes"] == SEVERITY and body["images"] == len(picks)
        got = [p["predicted_class"] for p in body["predictions"]]
        assert got == ["Control"] + SEVERITY
        for p in body["predictions"]:
            assert set(p["probabilities"]) == set(SEVERITY) and not (set(p["probabilities"]) & CONDITION)
            assert abs(sum(p["probabilities"].values()) - 1) < 1e-3
            assert 0 <= p["expected_grade"] <= 3 and p["overlay"].startswith("data:image/jpeg")


@needs_bundle
def test_viewer_cannot_run_and_upload_is_required(tmp_path):
    with client_for(make_config(tmp_path), "viewer") as c:
        img = DEMO / "Severe" / "Nuc_c_40x_1__Severe.jpg"
        assert c.post("/api/nucleus/severity/ai", files=[("files", (img.name, img.read_bytes(), "image/jpeg"))]).status_code == 403
    with client_for(make_config(tmp_path), "operator") as c:
        assert c.post("/api/nucleus/severity/ai").status_code == 422


def test_missing_bundle_gives_409(tmp_path):
    cfg = make_config(tmp_path, nucleus_ai_bundle_override=tmp_path / "no_bundle")
    with client_for(cfg, "operator") as c:
        assert c.get("/api/nucleus/severity/ai/model").json()["available"] is False
        r = c.post("/api/nucleus/severity/ai", files=[("files", ("x.png", b"not-an-image", "image/png"))])
        assert r.status_code == 409
