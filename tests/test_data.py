from __future__ import annotations

import csv
import io
import json
import zipfile

import numpy as np
from PIL import Image

from cornea_ml.data import (
    assign_duplicate_groups,
    audit_archive,
    iter_archive_images,
    open_image_record,
    safe_member_path,
    validate_severity_annotations,
    validate_group_pilot_records,
)


def _jpeg(color: tuple[int, int, int], size: tuple[int, int] = (48, 32)) -> bytes:
    image = Image.new("RGB", size, color)
    output = io.BytesIO()
    image.save(output, format="JPEG")
    return output.getvalue()


def test_safe_archive_paths():
    assert safe_member_path("PAMR/a.jpg") == "PAMR/a.jpg"
    assert safe_member_path("../../outside.jpg") is None
    assert safe_member_path("C:\\outside.jpg") is None
    assert safe_member_path("/absolute/path.jpg") is None


def test_nested_zip_and_unsafe_members_are_audited_without_extraction(tmp_path):
    nested_bytes = io.BytesIO()
    with zipfile.ZipFile(nested_bytes, "w") as nested:
        nested.writestr("Control/a.jpg", _jpeg((20, 40, 80)))
        nested.writestr("../../outside.jpg", _jpeg((80, 40, 20)))
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as outer:
        outer.writestr("Nucleus/Control/Control.zip", nested_bytes.getvalue())
        outer.writestr("PAMR/Hypo/7 day hypo/40x/h7/a.jpg", _jpeg((255, 0, 0)))
    records, unsafe, _ = iter_archive_images(archive)
    assert len(records) == 2
    assert len(unsafe) == 1
    nested = next(r for r in records if r["nested_member"])
    assert open_image_record(archive, nested).size == (48, 32)
    report = audit_archive(archive, tmp_path, tmp_path / "out")
    assert report["nested_zip_image_count"] == 1
    assert report["unsafe_archive_members"]
    assert (tmp_path / "out" / "manifests" / "images.csv").exists()
    assert (tmp_path / "out" / "reports" / "contact_sheet.jpg").exists()


def test_gif_is_one_sample_and_uses_first_frame(tmp_path):
    frames = [Image.new("RGB", (20, 18), color) for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255))]
    gif = io.BytesIO()
    frames[0].save(gif, format="GIF", save_all=True, append_images=frames[1:], duration=80, loop=0)
    archive = tmp_path / "gif.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("PAMR/Hypo/7 day hypo/40x/m7/clip.gif", gif.getvalue())
    records, _, _ = iter_archive_images(archive)
    assert len(records) == 1
    assert records[0]["frame_count"] == 3
    assert records[0]["representative_frame_policy"] == "first_frame_only"
    assert open_image_record(archive, records[0]).getpixel((0, 0))[0] > 200


def test_duplicate_detection_groups_exact_and_near_images():
    records = [
        {"relative_path": "a.jpg", "sha256": "same", "phash": "0000000000000000"},
        {"relative_path": "b.jpg", "sha256": "same", "phash": "0000000000000000"},
        {"relative_path": "c.jpg", "sha256": "other", "phash": "0000000000000001"},
    ]
    result = assign_duplicate_groups(records, phash_threshold=4)
    assert len(result["exact_duplicate_pairs"]) == 1
    assert result["duplicate_group_count"] == 1
    assert records[0]["duplicate_group"] == records[2]["duplicate_group"]


def test_invalid_and_missing_severity_labels_are_reported(tmp_path):
    records = [{"image_id": str(i), "relative_path": f"{i}.jpg"} for i in range(4)]
    path = tmp_path / "labels.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "severity_label"])
        writer.writeheader()
        writer.writerows([
            {"image_id": "0", "severity_label": "Control"},
            {"image_id": "1", "severity_label": "mild-ish"},
            {"image_id": "2", "severity_label": ""},
        ])
    labels, issues = validate_severity_annotations(path, records)
    assert labels == {"0": "Control"}
    assert any("invalid or missing" in issue for issue in issues)
    assert any("lack a valid" in issue for issue in issues)
    assert any("all four severity classes" in issue for issue in issues)


def test_severity_validator_ignores_non_target_marker_rows(tmp_path):
    records = [{"image_id": str(i), "relative_path": f"{i}.jpg"} for i in range(4)]
    ignored = [{"image_id": "nucleus", "relative_path": "nucleus.jpg"}]
    path = tmp_path / "marker_labels.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_id", "severity_label"])
        writer.writeheader()
        writer.writerows([
            {"image_id": "0", "severity_label": "Control"},
            {"image_id": "1", "severity_label": "Mild"},
            {"image_id": "2", "severity_label": "Moderate"},
            {"image_id": "3", "severity_label": "Severe"},
            {"image_id": "nucleus", "severity_label": ""},
        ])
    labels, issues = validate_severity_annotations(path, records, ignored_records=ignored)
    assert len(labels) == 4
    assert issues == []


def test_pilot_class_and_marker_validation():
    rows = [
        {"marker": "PAMR", "source_group": "h7", "corrupt": False},
        {"marker": "PAMR", "source_group": "h7", "corrupt": False},
        {"marker": "PAMR", "source_group": "hm7", "corrupt": False},
        {"marker": "Nucleus", "source_group": "", "corrupt": False},
    ]
    eligible, counts, issues = validate_group_pilot_records(rows)
    assert len(eligible) == 3
    assert counts == {"h7": 2, "hm7": 1}
    assert len(issues) == 2  # m7 absent; hm7 has only one valid image
