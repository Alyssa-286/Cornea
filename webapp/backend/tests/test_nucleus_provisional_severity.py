"""Provisional (research-derived) four-class severity endpoint: schema, class vocabulary, separation from validated severity."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from conftest import client_for, make_config

ROOT = Path(__file__).resolve().parents[3]
CONTROL_IMG = ROOT / "datasets" / "Nucleus" / "Control" / "40x" / "Nuc_c_40x_1.jpg"
REF = ROOT / "reports" / "NUCLEUS_SEVERITY_VISUAL_REVIEW" / "features.json"
SEVERITY = {"CONTROL", "MILD", "MODERATE", "SEVERE"}
CONDITION = {"Control", "Hypo", "Hypo+Met", "Met"}

pytestmark = pytest.mark.skipif(not (CONTROL_IMG.is_file() and REF.is_file()),
                                reason="needs the dataset and scripts/nucleus_provisional_grading.py output")


def _blank_png() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (64, 64), (0, 0, 0)).save(b, format="PNG")
    return b.getvalue()


def test_provisional_schema_and_vocabulary(tmp_path):
    with client_for(make_config(tmp_path), "operator") as c:
        r = c.post("/api/nucleus/severity/provisional",
                   files=[("files", (CONTROL_IMG.name, CONTROL_IMG.read_bytes(), "image/jpeg")),
                          ("files", ("blank.png", _blank_png(), "image/png"))])
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["task"] == "corneal_endothelial_severity" and body["validated"] is False
        assert set(body["classes"]) == SEVERITY
        real, blank = body["predictions"]
        assert real["prediction"] in SEVERITY and real["evidence_status"] == "PROVISIONAL"
        assert set(real["class_probabilities"]) == SEVERITY
        assert abs(sum(real["class_probabilities"].values()) - 1) < 1e-3
        assert real["measured_features"]["nuclei_count"] >= 15 and real["overlay"].startswith("data:image/jpeg")
        assert blank["prediction"] == "INSUFFICIENT_EVIDENCE" and blank["evidence_status"] == "INSUFFICIENT_EVIDENCE"
        for p in body["predictions"]:  # condition-pilot labels must never appear as a severity output
            assert p["prediction"] not in CONDITION
            assert not (set(p["class_probabilities"] or {}) & CONDITION)


def test_provisional_requires_files_and_validated_route_stays_blocked(tmp_path):
    with client_for(make_config(tmp_path), "operator") as c:
        assert c.post("/api/nucleus/severity/provisional").status_code == 422
        r = c.post("/api/nucleus/severity/provisional?pixel_size_um=50",
                   files=[("files", (CONTROL_IMG.name, CONTROL_IMG.read_bytes(), "image/jpeg"))])
        assert r.status_code == 422
        v = c.post("/api/nucleus/severity/predict",
                   files=[("files", (CONTROL_IMG.name, CONTROL_IMG.read_bytes(), "image/jpeg"))])
        assert v.status_code == 409  # expert-validated severity remains unavailable


def test_provisional_requires_operator(tmp_path):
    with client_for(make_config(tmp_path), "viewer") as c:
        r = c.post("/api/nucleus/severity/provisional",
                   files=[("files", (CONTROL_IMG.name, CONTROL_IMG.read_bytes(), "image/jpeg"))])
        assert r.status_code == 403
