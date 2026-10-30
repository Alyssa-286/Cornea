"""Expert four-class severity annotation workspace, training-readiness checks and model gating.

- Labels are only ever stored from an explicit expert entry; nothing is derived from folder
  names, h7/hm7/m7 groups or model output.
- Nucleus images are never accepted as PAMR (or ZO-1) images, so they cannot become PAMR controls.
- Annotations live in the project-owned ``severity_annotations`` table; exports go to
  ``webapp/data/exports``. The original manifests are read-only.
- Severity prediction is enabled only if ``app/corneascope/severity.py`` validates a genuinely
  trained four-class run (manifest, class map, model hash, training manifest).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from . import SEVERITY_CLASSES, SEVERITY_UNAVAILABLE
from .ai import _corneascope, research_settings
from .config import AppConfig
from .db import Database, utcnow

MARKERS = ("PAMR", "ZO-1")
RASTER = {"JPEG", "PNG", "GIF", "TIFF", "BMP", "WEBP"}
SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,59}$")
ID_FIELD_RE = re.compile(r"^[A-Za-z0-9._/ -]{0,60}$")
MIN_GROUPS_FOR_CV = 5
EXPORT_FIELDS = ("image_id", "image_ref", "relative_path", "image_sha256", "marker", "recorded_marker", "source_folder_group",
                 "duplicate_group", "sample_id", "animal_id", "cornea_id", "field_id", "severity_label", "annotator",
                 "annotation_date", "notes")


class AnnotationError(ValueError):
    pass


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=4)
def _catalogue_cached(workspace_root: str, images_csv: str, workspace_csv: str) -> tuple[dict[str, dict[str, Any]], ...]:
    root = Path(workspace_root)
    images: dict[str, dict[str, Any]] = {}
    archive_shas = set()
    for r in _read_csv(Path(images_csv)):
        ref = f"archive:{r['image_id']}"
        archive_shas.add(r["sha256"])
        images[ref] = {"ref": ref, "source": "archive", "image_id": r["image_id"], "relative_path": r["relative_path"],
                       "filename": PurePosixPath(r["relative_path"]).name, "recorded_marker": r.get("marker", ""),
                       "source_folder_group": r.get("source_group", ""), "duplicate_group": r.get("duplicate_group", ""),
                       "sha256": r["sha256"], "outer_member": r.get("outer_member", ""), "nested_member": r.get("nested_member", ""),
                       "width": r.get("width", ""), "height": r.get("height", "")}
    for r in _read_csv(Path(workspace_csv)):
        if r.get("format", "").upper() not in RASTER or not (root / r["relative_path"]).is_file():
            continue
        first = PurePosixPath(r["relative_path"]).parts[0]
        ref = f"workspace:{r['image_id']}"
        images[ref] = {"ref": ref, "source": "workspace", "image_id": r["image_id"], "relative_path": r["relative_path"],
                       "filename": PurePosixPath(r["relative_path"]).name,
                       "recorded_marker": first if first in ("PAMR", "Nucleus") else "",
                       "source_folder_group": "", "duplicate_group": r.get("duplicate_group", ""), "sha256": r["sha256"],
                       "also_in_archive": r["sha256"] in archive_shas, "width": r.get("width", ""), "height": r.get("height", "")}
    return (images,)


class SeverityWorkspace:
    def __init__(self, config: AppConfig):
        self.config = config
        self.settings = research_settings(config)

    # ------------------------------------------------------------- catalogue
    def catalogue(self) -> dict[str, dict[str, Any]]:
        s = self.settings
        return _catalogue_cached(str(s.workspace_root), str(s.images_manifest), str(s.workspace_manifest))[0]

    def image(self, ref: str) -> dict[str, Any]:
        record = self.catalogue().get(ref)
        if record is None:
            raise AnnotationError("Unknown source image")
        return record

    def open_image(self, ref: str) -> Image.Image:
        rec = self.image(ref)
        if rec["source"] == "archive":
            with zipfile.ZipFile(self.settings.archive) as outer:
                blob = outer.read(rec["outer_member"])
            if rec["nested_member"]:
                with zipfile.ZipFile(io.BytesIO(blob)) as nested:
                    blob = nested.read(rec["nested_member"])
            source = io.BytesIO(blob)
        else:
            source = self.settings.workspace_root / rec["relative_path"]
        with Image.open(source) as im:
            im.seek(0)
            return im.convert("RGB").copy()

    def thumbnail(self, ref: str, size: int) -> Path:
        size = 1024 if size > 400 else 320
        self.image(ref)
        name = hashlib.sha256(f"{ref}:{size}".encode()).hexdigest()[:32] + ".jpg"
        target = self.config.thumbs_dir / name
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            im = self.open_image(ref)
            im.thumbnail((size, size), Image.Resampling.LANCZOS)
            im.save(target, "JPEG", quality=85)
        return target

    def list_images(self, db: Database, marker: str = "", source: str = "", q: str = "") -> list[dict[str, Any]]:
        counts = Counter(r["image_ref"] for r in db.query("SELECT image_ref FROM severity_annotations"))
        out = []
        for rec in self.catalogue().values():
            if marker and rec["recorded_marker"] != marker:
                continue
            if source and rec["source"] != source:
                continue
            if q and q.lower() not in rec["relative_path"].lower():
                continue
            public = {k: v for k, v in rec.items() if k not in ("outer_member", "nested_member")}
            out.append({**public, "annotation_count": counts.get(rec["ref"], 0)})
        return sorted(out, key=lambda r: (r["source"], r["relative_path"]))

    # ------------------------------------------------------------- annotations
    def _validate(self, data: dict[str, Any]) -> dict[str, Any]:
        rec = self.image(str(data.get("image_ref", "")))
        marker = str(data.get("marker", "")).strip()
        if marker not in MARKERS:
            raise AnnotationError("Select the marker explicitly: PAMR or ZO-1")
        if rec["recorded_marker"] == "Nucleus":
            raise AnnotationError("Nucleus images are not PAMR or ZO-1 images and cannot be annotated (or used as PAMR controls)")
        if rec["recorded_marker"] and rec["recorded_marker"] != marker:
            raise AnnotationError(f"This image is recorded as {rec['recorded_marker']} in the manifest; it cannot be labelled as {marker}")
        label = str(data.get("severity_label", "")).strip()
        if label not in SEVERITY_CLASSES:
            raise AnnotationError("The expert must explicitly select Control, Mild, Moderate or Severe")
        sample_id = str(data.get("sample_id", "")).strip()
        if not SAMPLE_ID_RE.match(sample_id):
            raise AnnotationError("Sample ID is required (letters, digits, '.', '_', '/', '-'; max 60)")
        out = {"image_ref": rec["ref"], "image_sha256": rec["sha256"], "relative_path": rec["relative_path"],
               "recorded_marker": rec["recorded_marker"], "source_folder_group": rec["source_folder_group"],
               "duplicate_group": rec["duplicate_group"], "sample_id": sample_id, "marker": marker, "severity_label": label}
        for key in ("animal_donor_id", "specimen_id", "field_of_view_id", "annotator"):
            value = str(data.get(key, "") or "").strip()
            if not ID_FIELD_RE.match(value):
                raise AnnotationError(f"{key} may contain letters, digits, spaces and . _ / - (max 60)")
            out[key] = value
        notes = str(data.get("notes", "") or "").strip()
        if len(notes) > 2000:
            raise AnnotationError("notes must be at most 2000 characters")
        out["notes"] = notes
        return out

    def create(self, db: Database, data: dict[str, Any], actor: str) -> dict[str, Any]:
        values = self._validate(data)
        now = utcnow()
        values.update(entered_by=actor, created_utc=now, updated_utc=now, revision=1)
        cur = db.execute(f"INSERT INTO severity_annotations({', '.join(values)}) VALUES({', '.join('?' * len(values))})",
                         list(values.values()))
        row = db.one("SELECT * FROM severity_annotations WHERE id = ?", (cur.lastrowid,))
        db.audit(actor, "annotation.create", "severity_annotation", row["id"],
                 {k: row[k] for k in ("image_ref", "sample_id", "marker", "severity_label", "annotator")})
        return row

    def update(self, db: Database, ann_id: int, data: dict[str, Any], actor: str) -> dict[str, Any]:
        before = db.one("SELECT * FROM severity_annotations WHERE id = ?", (ann_id,))
        if before is None:
            raise AnnotationError("Annotation not found")
        values = self._validate({**before, **data})
        changes = {k: {"before": before[k], "after": v} for k, v in values.items() if before[k] != v}
        if not changes:
            return before
        values.update(updated_utc=utcnow(), revision=before["revision"] + 1)
        db.execute(f"UPDATE severity_annotations SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", [*values.values(), ann_id])
        db.audit(actor, "annotation.update", "severity_annotation", ann_id, changes)
        return db.one("SELECT * FROM severity_annotations WHERE id = ?", (ann_id,))

    def delete(self, db: Database, ann_id: int, actor: str) -> None:
        before = db.one("SELECT * FROM severity_annotations WHERE id = ?", (ann_id,))
        if before is None:
            raise AnnotationError("Annotation not found")
        db.execute("DELETE FROM severity_annotations WHERE id = ?", (ann_id,))
        db.audit(actor, "annotation.delete", "severity_annotation", ann_id, before)

    # ------------------------------------------------------------- readiness
    def readiness(self, db: Database, marker: str) -> dict[str, Any]:
        if marker not in MARKERS:
            raise AnnotationError("marker must be PAMR or ZO-1")
        catalogue = self.catalogue().values()
        eligible = {r["sha256"]: r for r in catalogue if r["recorded_marker"] == marker}
        anns = db.query("SELECT * FROM severity_annotations WHERE marker = ?", (marker,))
        labelled = {a["image_sha256"] for a in anns}
        by_sha: dict[str, set[str]] = defaultdict(set)
        per_sha = Counter(a["image_sha256"] for a in anns)
        cluster_labels: dict[str, set[str]] = defaultdict(set)
        for a in anns:
            by_sha[a["image_sha256"]].add(a["severity_label"])
            if a["duplicate_group"]:
                cluster_labels[a["duplicate_group"]].add(a["severity_label"])
        class_counts = {c: sum(1 for a in anns if a["severity_label"] == c) for c in SEVERITY_CLASSES}
        groups = {c: len({a["animal_donor_id"] for a in anns if a["severity_label"] == c and a["animal_donor_id"]})
                  for c in SEVERITY_CLASSES}
        missing_specimen = [a["id"] for a in anns if not a["animal_donor_id"] or not a["specimen_id"]]
        duplicate_images = [s for s, n in per_sha.items() if n > 1]
        conflicting = [s for s, labels in by_sha.items() if len(labels) > 1]
        cluster_conflicts = [g for g, labels in cluster_labels.items() if len(labels) > 1]
        unverified_marker = [a["id"] for a in anns if not a["recorded_marker"]]
        sample_reuse = [sid for sid, n in Counter(a["sample_id"] for a in anns).items() if n > 1]

        checks = []

        def check(name: str, ok: bool, detail: str, level_if_bad: str = "fail") -> None:
            checks.append({"requirement": name, "status": "pass" if ok else level_if_bad, "detail": detail})

        missing = len(set(eligible) - labelled)
        check("Expert labels for eligible images", bool(eligible) and missing == 0,
              f"{len(labelled & set(eligible))} of {len(eligible)} unique {marker} images labelled; {missing} missing"
              if eligible else f"No {marker} images exist in the audited manifests")
        check("All four classes present", all(class_counts.values()),
              ", ".join(f"{c}: {n}" for c, n in class_counts.items()))
        check("Specimen identifiers recorded", bool(anns) and not missing_specimen,
              f"{len(missing_specimen)} of {len(anns)} annotations lack an animal/donor or specimen ID" if anns else "No annotations yet")
        check(f"≥{MIN_GROUPS_FOR_CV} independent animals/donors per class (grouped 5-fold CV)",
              all(n >= MIN_GROUPS_FOR_CV for n in groups.values()),
              ", ".join(f"{c}: {n}" for c, n in groups.items()) + " distinct animal/donor IDs")
        check("No duplicate annotations of the same image", not duplicate_images,
              f"{len(duplicate_images)} image(s) annotated more than once", "warn")
        check("No conflicting labels (same image or audited duplicate cluster)", not conflicting and not cluster_conflicts,
              f"{len(conflicting)} image(s) and {len(cluster_conflicts)} duplicate cluster(s) with conflicting labels")
        check("Marker confirmed by manifest", not unverified_marker,
              f"{len(unverified_marker)} annotation(s) on images whose marker is not recorded in a manifest", "warn")
        if sample_reuse:
            checks.append({"requirement": "Sample ID reuse", "status": "info",
                           "detail": f"{len(sample_reuse)} sample ID(s) used on several images (fine for multiple fields of view)"})
        return {"marker": marker, "eligible_images": len(eligible), "annotations": len(anns),
                "labelled_images": len(labelled & set(eligible)), "missing_labels": missing,
                "class_counts": class_counts, "independent_groups": groups, "checks": checks,
                "ready_for_training": all(c["status"] != "fail" for c in checks)}

    # ------------------------------------------------------------- export & gating
    def export_csv(self, db: Database, marker: str, actor: str) -> tuple[str, str]:
        if marker not in MARKERS:
            raise AnnotationError("marker must be PAMR or ZO-1")
        rows = db.query("SELECT * FROM severity_annotations WHERE marker = ? ORDER BY id", (marker,))
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=EXPORT_FIELDS)
        writer.writeheader()
        for a in rows:
            writer.writerow({"image_id": a["image_ref"].split(":", 1)[1], "image_ref": a["image_ref"],
                             "relative_path": a["relative_path"], "image_sha256": a["image_sha256"], "marker": a["marker"],
                             "recorded_marker": a["recorded_marker"], "source_folder_group": a["source_folder_group"],
                             "duplicate_group": a["duplicate_group"], "sample_id": a["sample_id"],
                             "animal_id": a["animal_donor_id"], "cornea_id": a["specimen_id"], "field_id": a["field_of_view_id"],
                             "severity_label": a["severity_label"], "annotator": a["annotator"],
                             "annotation_date": a["updated_utc"], "notes": a["notes"]})
        name = f"severity_training_manifest_{marker}_{utcnow().replace(':', '').replace('-', '')}.csv"
        self.config.exports_dir.mkdir(parents=True, exist_ok=True)
        (self.config.exports_dir / name).write_text(buf.getvalue(), encoding="utf-8")
        db.audit(actor, "annotation.export", "severity_annotation", marker, {"rows": len(rows), "file": name})
        return name, buf.getvalue()

    def model_gate(self) -> dict[str, Any]:
        _, _, _, severity = _corneascope()
        candidates = severity.discover_severity_models(self.settings)
        valid = [c for c in candidates if c.valid]
        return {
            "available": bool(valid),
            "message": "" if valid else SEVERITY_UNAVAILABLE,
            "candidates_checked": [{"directory": self.settings.rel(c.directory), "valid": c.valid, "reasons": c.reasons}
                                   for c in candidates],
            "search_patterns": list(self.settings.severity_model_globs),
            "classes": list(SEVERITY_CLASSES),
        }
