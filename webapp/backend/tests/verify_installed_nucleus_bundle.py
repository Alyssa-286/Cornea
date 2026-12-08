"""Manual verification of the INSTALLED exports/nucleus_final_export in a throwaway CorneaScope instance.

Not collected by pytest (no test_ prefix). Uses the test helpers' generated accounts and a temporary data dir, so the
real CorneaScope database is never touched. Prints a JSON summary for the demo report.

  cd webapp/backend && ../../.venv_app/Scripts/python.exe tests/verify_installed_nucleus_bundle.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from conftest import client_for, make_config  # noqa: E402

ROOT = HERE.parents[2]
SAMPLES = ROOT / "exports" / "nucleus_final_export" / "sample_inputs"


def main() -> int:
    out: dict = {}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:  # Windows keeps the SQLite file locked briefly
        with client_for(make_config(Path(td)), "operator") as c:
            st = c.post("/api/nucleus/model/load").json()
            out["model"] = {k: st.get(k) for k in ("state", "task_id", "model_version", "classes", "model_kind",
                                                     "severity_available", "error")}
            imgs = sorted(p for p in SAMPLES.iterdir() if p.suffix.lower() in (".jpg", ".png"))
            one = c.post("/api/nucleus/predict", files=[("files", (imgs[0].name, imgs[0].read_bytes(), "image/jpeg"))])
            out["single_status"] = one.status_code
            preds = one.json().get("predictions", []) if one.status_code == 200 else []
            batch = c.post("/api/nucleus/predict",
                           files=[("files", (p.name, p.read_bytes(), "image/jpeg")) for p in imgs])
            out["batch_status"] = batch.status_code
            bp = batch.json().get("predictions", []) if batch.status_code == 200 else []
            out["batch"] = [{"file": p.get("input_file") or p.get("filename") or p.get("name"),
                             "predicted": p.get("predicted_class"),
                             "prob_sum": round(sum((p.get("probabilities") or {}).values()), 6)} for p in bp]
            out["single"] = out["batch"][:1] if preds else one.text[:300]
            sev = c.post("/api/nucleus/severity/predict",
                         files=[("files", (imgs[0].name, imgs[0].read_bytes(), "image/jpeg"))])
            out["severity_predict_status"] = sev.status_code
            out["severity_predict_detail"] = sev.json().get("detail") if sev.status_code != 200 else "UNEXPECTED 200"
            steps = c.get("/api/nucleus/pipeline").json().get("steps", [])
            out["pipeline"] = [(s["step"], s["state"]) for s in steps]
            out["storage_units_status"] = c.get("/api/units").status_code
            out["dashboard_status"] = c.get("/api/dashboard").status_code
    print(json.dumps(out, indent=1))
    ok = (out["model"]["state"] == "ready" and out["model"]["task_id"] == "condition"
          and out["model"]["severity_available"] is False and out["batch_status"] == 200
          and out["severity_predict_status"] == 409 and all(abs(b["prob_sum"] - 1) < 1e-5 for b in out["batch"]))
    print("INSTALLED BUNDLE VERIFIED" if ok else "VERIFICATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
