"""Severity-training readiness checklist computed from the annotation store and the audited manifest."""

from __future__ import annotations

import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import SEVERITY_CLASSES
from .annotations import AnnotationStore
from .config import Settings, ensure_project_src_on_path
from .images import ImageRecord

PASS, FAIL, WARN = "pass", "fail", "warn"
OUTER_SPLITS = 5
MIN_GROUPS_PER_CLASS = 2  # hard minimum enforced by train_severity.py


def pipeline_applies_duplicate_groups(settings: Settings) -> bool:
    """True only if the archive reader used by train_severity.py attaches audited duplicate clusters."""
    ensure_project_src_on_path(settings)
    from cornea_ml.data import iter_archive_images
    records, _, _ = iter_archive_images(settings.archive)
    return bool(records) and all("duplicate_group" in r for r in records)


def training_command(settings: Settings, csv_path: Path, marker: str) -> str:
    return (f"python scripts/train_severity.py --archive .\\{settings.archive.name} --project-root . "
            f"--annotations .\\{settings.rel(csv_path).replace('/', chr(92))} --marker {marker}")


def evaluate(settings: Settings, store: AnnotationStore, archive: list[ImageRecord], marker: str,
             pipeline_groups_duplicates: bool | None) -> dict[str, Any]:
    rows = store.load()
    known = {r.sample_id: r for r in archive}
    eligible = [r for r in archive if r.recorded_marker == marker]
    reviewed = {k: v for k, v in rows.items() if v["status"] == "reviewed" and v["source"] == "archive" and v["marker"] == marker}
    checks: list[dict[str, str]] = []

    def add(name: str, state: str, detail: str) -> None:
        checks.append({"requirement": name, "status": state, "detail": detail})

    bad_paths = [sid for sid, v in rows.items() if v["source"] == "archive" and (sid not in known or known[sid].relative_path != v["relative_path"] or known[sid].sha256 != v["sha256"])]
    add("Valid image paths", PASS if not bad_paths else FAIL,
        f"{len(rows)} annotation rows; {len(bad_paths)} archive rows do not match the audited manifest" if rows else "No annotation rows yet")
    no_marker = [sid for sid, v in rows.items() if v["status"] == "reviewed" and not v["marker"]]
    add("Explicit marker assignment", PASS if rows and not no_marker else FAIL,
        f"{len(no_marker)} reviewed rows lack a marker" if rows else "No reviewed annotations")
    add(f"Eligible {marker} images in the audited archive", PASS if eligible else FAIL,
        f"{len(eligible)} {marker} images" + ("" if eligible else f"; the archive contains no {marker} images (training cannot start for this marker)"))
    labelled = [r for r in eligible if r.sample_id in reviewed]
    add("Explicit expert-assigned label for every eligible image", PASS if eligible and len(labelled) == len(eligible) else FAIL,
        f"{len(labelled)} of {len(eligible)} eligible {marker} images have a reviewed expert label (train_severity.py requires all)")
    class_counts = Counter(reviewed[r.sample_id]["severity_label"] for r in labelled)
    missing_classes = [c for c in SEVERITY_CLASSES if not class_counts.get(c)]
    add("All four classes present", PASS if not missing_classes else FAIL,
        "counts: " + ", ".join(f"{c} {class_counts.get(c, 0)}" for c in SEVERITY_CLASSES))
    add("Unique sample IDs", PASS if len(rows) == len(set(rows)) else FAIL, "annotation store is keyed by immutable sample_id")

    clusters: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in eligible:
        clusters[r.duplicate_group or r.sample_id].append(r)
    multi = {g: m for g, m in clusters.items() if len(m) > 1}
    conflicts = [g for g, members in multi.items()
                 if len({reviewed[m.sample_id]["severity_label"] for m in members if m.sample_id in reviewed}) > 1]
    if pipeline_groups_duplicates is None:
        add("Duplicate group isolation in training folds", WARN, "pipeline grouping not checked yet")
    else:
        add("Duplicate group isolation in training folds", PASS if pipeline_groups_duplicates else FAIL,
            f"{len(multi)} audited duplicate clusters among eligible images; "
            + ("the training pipeline attaches them to folds" if pipeline_groups_duplicates else
               "the current archive reader does not attach audited duplicate clusters, so train_severity.py would split them across folds (see erratum); fix before training"))
    with_bio = [v for v in reviewed.values() if v["animal_id"] or v["cornea_id"]]
    add("Biological specimen grouping (animal / cornea / field)", PASS if reviewed and len(with_bio) == len(reviewed) else WARN,
        f"{len(with_bio)} of {len(reviewed)} reviewed rows carry animal or cornea IDs; without them CV may be optimistic")
    groups_per_class = {c: len({(known[s].duplicate_group or s) for s, v in reviewed.items() if v["severity_label"] == c and s in known}) for c in SEVERITY_CLASSES}
    add("Per-class unique group counts", PASS if min(groups_per_class.values()) >= MIN_GROUPS_PER_CLASS else FAIL,
        ", ".join(f"{c} {n}" for c, n in groups_per_class.items()) + f" (minimum {MIN_GROUPS_PER_CLASS} each)")
    pending = [v for v in rows.values() if v["status"] == "pending"]
    add("Missing and conflicting annotations", PASS if not conflicts and len(labelled) == len(eligible) and eligible else FAIL,
        f"{len(eligible) - len(labelled)} eligible images unlabelled; {len(pending)} rows pending review; {len(conflicts)} duplicate clusters with conflicting labels")
    effective = min([OUTER_SPLITS, *groups_per_class.values()]) if reviewed else 0
    add("Enough examples for grouped 5-fold outer CV", PASS if effective >= OUTER_SPLITS else (WARN if effective >= MIN_GROUPS_PER_CLASS else FAIL),
        f"effective outer folds = {effective} (needs ≥{OUTER_SPLITS} groups per class for the configured 5 folds; pipeline minimum is {MIN_GROUPS_PER_CLASS})")

    pipeline_issues: list[str] = []
    training_csv = None
    if reviewed:
        training_csv = store.write_training_csv(marker, {r.sample_id: r.recorded_group for r in archive})
        ensure_project_src_on_path(settings)
        from cornea_ml.data import validate_severity_annotations
        records = [{"image_id": r.sample_id, "relative_path": r.relative_path} for r in eligible]
        ignored = [{"image_id": r.sample_id, "relative_path": r.relative_path} for r in archive if r.recorded_marker != marker]
        _, pipeline_issues = validate_severity_annotations(training_csv, records, ignored_records=ignored)
        add("Project validator (cornea_ml.data.validate_severity_annotations)", PASS if not pipeline_issues else FAIL,
            "no issues" if not pipeline_issues else f"{len(pipeline_issues)} issue(s): " + "; ".join(pipeline_issues[:4]))
    ready = all(c["status"] != FAIL for c in checks)
    return {"marker": marker, "checks": checks, "ready": ready, "training_csv": training_csv,
            "command": training_command(settings, training_csv, marker) if (ready and training_csv) else "",
            "class_counts": dict(class_counts), "groups_per_class": groups_per_class, "pipeline_issues": pipeline_issues}
