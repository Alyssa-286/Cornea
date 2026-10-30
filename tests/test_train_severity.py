from __future__ import annotations

import io
import json
import zipfile

from PIL import Image

from cornea_ml.train import train_severity_task


def test_missing_severity_annotations_write_blocker_and_do_not_fit(tmp_path):
    image_bytes = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 20, 20)).save(image_bytes, format="JPEG")
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("PAMR/Hypo/7 day hypo/40x/h7/one.jpg", image_bytes.getvalue())
        z.writestr("Nucleus/Control/40x/control.jpg", image_bytes.getvalue())
    status = train_severity_task(archive, tmp_path, annotation_csv=None, output_root=tmp_path / "runs")
    assert status["training_status"] == "blocked"
    assert status["marker"] == "PAMR"
    assert status["eligible_marker_image_count"] == 1
    assert "No expert-verified" in " ".join(status["issues"])
    assert (tmp_path / "reports" / "severity_training_blocker.json").exists()
    assert not (tmp_path / "runs").exists()
    assert json.loads((tmp_path / "reports" / "severity_training_blocker.json").read_text())["training_status"] == "blocked"
