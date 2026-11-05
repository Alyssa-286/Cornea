"""Nucleus severity routing: severity is served only by a bundle that declares task_id == "severity" with the ordered four
classes; condition bundles keep it gated. Plus the pipeline-readiness and analysis-report endpoints.

The tiny severity bundle below is built with RANDOM (untrained) weights inside a pytest temp folder purely to exercise the
routing/inference code path; it is not a model and its outputs mean nothing.
"""

import hashlib
import io
import json
import shutil
import subprocess
import sys

import pytest
from PIL import Image

from conftest import client_for, make_config
from corneascope_server.config import PROJECT_ROOT

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
SEVERITY = ["Control", "Mild", "Moderate", "Severe"]


_MAKE_CKPT = """
import sys, torch
sys.path.insert(0, sys.argv[1])
from cornea_ml.nucleus.finetune import FinetuneConfig, NucleusNet
torch.manual_seed(0)
net, _ = NucleusNet.create("resnet18", "corn", 4, pretrained=False)
cfg = FinetuneConfig(arch="resnet18", head="corn", image_size=64).__dict__
torch.save({"state_dict": net.state_dict(), "config": cfg, "classes": ["Control", "Mild", "Moderate", "Severe"],
            "task": sys.argv[3]}, sys.argv[2])
"""


def _severity_bundle(tmp_path, task_id="severity", classes=SEVERITY):
    # Built in a separate isolated process: in this test process 'cornea_ml' may already be the PAMR bundle's package.
    b = tmp_path / "nucleus_test_bundle"
    (b / "model").mkdir(parents=True)
    subprocess.run([sys.executable, "-I", "-c", _MAKE_CKPT, str(PROJECT_ROOT / "src"), str(b / "model" / "model_final.pt"), task_id],
                   check=True, timeout=300)
    digest = hashlib.sha256((b / "model" / "model_final.pt").read_bytes()).hexdigest()
    (b / "model_manifest.json").write_text(json.dumps({
        "module": "nucleus", "marker": "Nucleus", "task_id": task_id, "task": f"{task_id} (pytest routing bundle)",
        "notice": "pytest routing bundle with random weights", "model_version": "pytest-0", "classes": classes,
        "model_kind": "torch_finetune", "feature_set": "finetune:resnet18", "estimator": "finetune_corn",
        "model_file": "model/model_final.pt", "model_sha256": digest}), encoding="utf-8")
    shutil.copytree(PROJECT_ROOT / "src" / "cornea_ml", b / "code" / "cornea_nucleus", ignore=shutil.ignore_patterns("__pycache__"))
    return b


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (0, 0, 180)).save(buf, "PNG")
    return buf.getvalue()


def test_severity_bundle_enables_severity_route(tmp_path):
    cfg = make_config(tmp_path, nucleus_bundle_override=_severity_bundle(tmp_path))
    with client_for(cfg, "operator") as c:
        st = c.post("/api/nucleus/model/load").json()
        assert st["state"] == "ready", st["error"]
        assert st["severity_available"] is True and st["task_id"] == "severity" and st["model_kind"] == "torch_finetune"
        r = c.post("/api/nucleus/severity/predict", files=[("files", ("a.png", _png(), "image/png"))])
        assert r.status_code == 200, r.text
        p = r.json()["predictions"][0]
        assert set(p["probabilities"]) == set(SEVERITY) and abs(sum(p["probabilities"].values()) - 1) < 1e-6
        assert c.post("/api/nucleus/severity/predict").status_code == 422  # no files
        steps = {s["step"]: s for s in c.get("/api/nucleus/pipeline").json()["steps"]}
        assert steps["Validated four-class severity model exported and loaded"]["state"] == "done"
        assert c.get("/api/units").status_code == 200  # storage monitoring unaffected


def test_wrong_class_order_or_condition_bundle_keeps_severity_gated(tmp_path):
    bad = _severity_bundle(tmp_path / "a", classes=["Mild", "Control", "Moderate", "Severe"])
    with client_for(make_config(tmp_path / "a", nucleus_bundle_override=bad), "operator") as c:
        assert c.get("/api/nucleus/model").json()["severity_available"] is False
        assert c.post("/api/nucleus/severity/predict", files=[("files", ("a.png", _png(), "image/png"))]).status_code == 409
    cond = _severity_bundle(tmp_path / "b", task_id="condition", classes=SEVERITY)
    with client_for(make_config(tmp_path / "b", nucleus_bundle_override=cond), "operator") as c:
        assert c.get("/api/nucleus/model").json()["severity_available"] is False
        assert c.post("/api/nucleus/severity/predict", files=[("files", ("a.png", _png(), "image/png"))]).status_code == 409


def test_pipeline_status_and_analysis_report(tmp_path):
    with client_for(make_config(tmp_path), "viewer") as c:
        pipe = c.get("/api/nucleus/pipeline").json()
        steps = {s["step"]: s["state"] for s in pipe["steps"]}
        assert steps["Expert severity labels (>= 2 independent groups per class)"] == "blocked"
        assert pipe["verified_labels"] == 0 and pipe["blocker_problems"]
        r = c.get("/api/nucleus/report.md")
        assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
        text = r.text
        assert "# CorneaScope Nucleus analysis report" in text and "Severity prediction available: **no**" in text
        names = {f["name"] for f in c.get("/api/nucleus/results").json().get("files", [])}
        assert "nucleus_group_manifest.csv" in names and "nucleus_label_manifest.csv" in names
