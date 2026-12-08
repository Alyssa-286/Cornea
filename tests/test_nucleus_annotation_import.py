"""Tests for scripts/nucleus_import_annotations.py (validation + safe merge). Uses temporary copies only."""

from __future__ import annotations

import csv
import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "datasets" / "Nucleus" / "annotations" / "nucleus_labels.csv"

spec = importlib.util.spec_from_file_location("nucleus_import_annotations", ROOT / "scripts" / "nucleus_import_annotations.py")
imp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(imp)


def _labels(tmp_path: Path) -> Path:
    p = tmp_path / "labels.csv"
    shutil.copy2(LABELS, p)
    return p


def _rows(p: Path) -> list[dict[str, str]]:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _sheet(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    p = tmp_path / "sheet.csv"
    fields = ["image_id", "expert_severity", "annotator", "annotation_date", "confidence", "disagreement_flag",
              "specimen_id", "comments"]
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({f: r.get(f, "") for f in fields})
    return p


def _two_groups(labels: list[dict[str, str]]) -> tuple[str, str]:
    seen, out = set(), []
    for r in labels:
        if r["leakage_group"] not in seen:
            seen.add(r["leakage_group"])
            out.append(r["image_id"])
        if len(out) == 2:
            return out[0], out[1]
    raise AssertionError


def test_rejects_invalid_class(tmp_path):
    lab = _labels(tmp_path)
    a, _ = _two_groups(_rows(lab))
    sheet = _sheet(tmp_path, [{"image_id": a, "expert_severity": "Very bad", "annotator": "X", "annotation_date": "2026-11-06"}])
    assert imp.main([str(sheet), "--labels", str(lab), "--report", str(tmp_path / "r.json")]) == 1
    assert _rows(lab) == _rows(LABELS)


def test_requires_annotator_and_date(tmp_path):
    lab = _labels(tmp_path)
    a, _ = _two_groups(_rows(lab))
    sheet = _sheet(tmp_path, [{"image_id": a, "expert_severity": "Mild"}])
    assert imp.main([str(sheet), "--labels", str(lab), "--report", str(tmp_path / "r.json")]) == 1


def test_merges_valid_rows_and_reports_gate(tmp_path):
    lab = _labels(tmp_path)
    a, b = _two_groups(_rows(lab))
    sheet = _sheet(tmp_path, [
        {"image_id": a, "expert_severity": " mild ", "annotator": "Expert A", "annotation_date": "06/11/2026", "confidence": "High"},
        {"image_id": b, "expert_severity": "Severe", "annotator": "Expert A", "annotation_date": "2026-11-06"},
    ])
    rc = imp.main([str(sheet), "--labels", str(lab), "--report", str(tmp_path / "r.json")])
    assert rc == 2  # merged, but two labels cannot satisfy the >= 2 groups per class gate
    got = {r["image_id"]: r for r in _rows(lab)}
    assert got[a]["severity_label"] == "Mild" and got[a]["annotation_date"] == "2026-11-06" and got[a]["confidence"] == "high"
    assert got[b]["severity_label"] == "Severe"
    assert sum(1 for r in got.values() if r["severity_label"]) == 2


def test_disagreement_not_used_as_label(tmp_path):
    lab = _labels(tmp_path)
    a, _ = _two_groups(_rows(lab))
    sheet = _sheet(tmp_path, [{"image_id": a, "expert_severity": "Moderate", "annotator": "A", "annotation_date": "2026-11-06",
                               "disagreement_flag": "yes"}])
    imp.main([str(sheet), "--labels", str(lab), "--report", str(tmp_path / "r.json")])
    row = {r["image_id"]: r for r in _rows(lab)}[a]
    assert row["severity_label"] == "" and "UNADJUDICATED grade: Moderate" in row["notes"]


def test_conflicting_grades_in_one_leakage_group_refused(tmp_path):
    lab = _labels(tmp_path)
    rows = _rows(lab)
    groups: dict[str, list[str]] = {}
    for r in rows:
        groups.setdefault(r["leakage_group"], []).append(r["image_id"])
    multi = next((ids for ids in groups.values() if len(ids) > 1), None)
    if multi is None:
        pytest.skip("no multi-image leakage group")
    sheet = _sheet(tmp_path, [
        {"image_id": multi[0], "expert_severity": "Mild", "annotator": "A", "annotation_date": "2026-11-06"},
        {"image_id": multi[1], "expert_severity": "Severe", "annotator": "A", "annotation_date": "2026-11-06"},
    ])
    assert imp.main([str(sheet), "--labels", str(lab), "--report", str(tmp_path / "r.json")]) == 1


def test_severity_path_end_to_end_with_synthetic_labels(tmp_path):
    """Code-path test only: SYNTHETIC labels in a temp copy (never the real file) must unblock the gate,
    load as the four ordered classes and give leakage-free group folds."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    from cornea_ml.nucleus import SEVERITY_CLASSES
    from cornea_ml.nucleus import tasks

    lab = _labels(tmp_path)
    pool_ids = {r["image_id"] for r in tasks.severity_pool(tasks.read_csv(tasks.MANIFEST))}
    rows, seen = [], {}
    for r in _rows(lab):
        if r["image_id"] not in pool_ids:
            continue
        g = r["leakage_group"]
        seen.setdefault(g, SEVERITY_CLASSES[len(seen) % 4])
        rows.append({"image_id": r["image_id"], "expert_severity": seen[g], "annotator": "SYNTHETIC-TEST",
                     "annotation_date": "2026-11-05"})
    assert imp.main([str(_sheet(tmp_path, rows)), "--labels", str(lab), "--report", str(tmp_path / "r.json")]) == 0
    task = tasks.load_task("severity", labels_path=lab)
    assert task.classes == list(SEVERITY_CLASSES) and task.ordinal_order == tuple(SEVERITY_CLASSES)
    assert min(task.group_counts().values()) >= 5
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(len(task.y)), task.y, task.groups):
        assert not set(task.groups[tr]) & set(task.groups[va])


def test_per_specimen_consistency(tmp_path):
    lab = _labels(tmp_path)
    a, b = _two_groups(_rows(lab))
    rows = [{"image_id": a, "expert_severity": "Mild", "annotator": "A", "annotation_date": "2026-11-06", "specimen_id": "C1"},
            {"image_id": b, "expert_severity": "Severe", "annotator": "A", "annotation_date": "2026-11-06", "specimen_id": "C1"}]
    assert imp.main([str(_sheet(tmp_path, rows)), "--labels", str(lab), "--per-specimen", "--dry-run",
                     "--report", str(tmp_path / "r.json")]) == 1
    assert imp.main([str(_sheet(tmp_path, rows)), "--labels", str(lab), "--dry-run",
                     "--report", str(tmp_path / "r.json")]) == 0
