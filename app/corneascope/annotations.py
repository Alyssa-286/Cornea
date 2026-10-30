"""Expert severity-annotation store (project-owned CSV + append-only change log).

Labels are only ever written from explicit reviewer input. Nothing here derives a label from
folder names, h7/hm7/m7 groups or model output. The original template is never modified.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import SEVERITY_CLASSES

MARKERS = ("PAMR", "ZO-1")
STATUSES = ("pending", "reviewed")
FIELDS = ("sample_id", "source", "relative_path", "original_filename", "sha256", "marker", "severity_label",
          "status", "annotator", "animal_id", "cornea_id", "field_id", "notes", "created_utc", "updated_utc", "revision")
EDITABLE = ("marker", "severity_label", "status", "annotator", "animal_id", "cornea_id", "field_id", "notes")
IMMUTABLE = ("source", "relative_path", "original_filename", "sha256")
TRAINING_FIELDS = ("image_id", "relative_path", "marker", "source_folder_group", "animal_id", "cornea_id", "field_id",
                   "severity_label", "annotator", "annotation_date", "notes")


class AnnotationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class AnnotationStore:
    def __init__(self, directory: Path, protected: tuple[Path, ...] = ()):
        self.directory = Path(directory)
        self.csv_path = self.directory / "severity_annotations.csv"
        self.log_path = self.directory / "severity_annotations_changes.jsonl"
        for path in protected:
            if Path(path).resolve() in {self.csv_path.resolve(), self.log_path.resolve()}:
                raise AnnotationError("Annotation store must not point at a protected source file.")

    def load(self) -> dict[str, dict[str, str]]:
        if not self.csv_path.is_file():
            return {}
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            return {row["sample_id"]: row for row in csv.DictReader(handle)}

    def history(self, sample_id: str | None = None) -> list[dict[str, Any]]:
        if not self.log_path.is_file():
            return []
        entries = [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return [e for e in entries if sample_id is None or e["sample_id"] == sample_id]

    @staticmethod
    def validate(values: dict[str, str]) -> list[str]:
        problems = []
        marker = values.get("marker", "")
        label = values.get("severity_label", "")
        status = values.get("status", "pending")
        if marker and marker not in MARKERS:
            problems.append(f"Marker must be one of {', '.join(MARKERS)}.")
        if label and label not in SEVERITY_CLASSES:
            problems.append(f"Severity label must be one of {', '.join(SEVERITY_CLASSES)}.")
        if status not in STATUSES:
            problems.append("Status must be pending or reviewed.")
        if status == "reviewed":
            if not marker:
                problems.append("A reviewed annotation needs an explicit marker.")
            if not label:
                problems.append("A reviewed annotation needs an explicit expert severity label.")
            if not values.get("annotator", "").strip():
                problems.append("A reviewed annotation needs an annotator identifier.")
        return problems

    def upsert(self, identity: dict[str, str], values: dict[str, str]) -> dict[str, str]:
        """Create or update one row keyed by the immutable sample_id; logs a before/after diff."""
        values = {k: str(values.get(k, "") or "").strip() for k in EDITABLE}
        values["status"] = values["status"] or "pending"
        problems = self.validate(values)
        if problems:
            raise AnnotationError(" ".join(problems))
        rows = self.load()
        sample_id = identity["sample_id"]
        before = rows.get(sample_id)
        if before:
            for key in IMMUTABLE:
                if before.get(key, "") != identity.get(key, ""):
                    raise AnnotationError(f"Immutable field {key} differs from the existing annotation for {sample_id}.")
            changes = {k: [before.get(k, ""), values[k]] for k in EDITABLE if before.get(k, "") != values[k]}
            if not changes:
                return before
            row = {**before, **values, "updated_utc": _now(), "revision": str(int(before.get("revision", "0") or 0) + 1)}
        else:
            stamp = _now()
            changes = {k: ["", values[k]] for k in EDITABLE if values[k]}
            row = {**{k: identity.get(k, "") for k in ("sample_id", *IMMUTABLE)}, **values, "created_utc": stamp, "updated_utc": stamp, "revision": "1"}
        rows[sample_id] = row
        self._write(rows)
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"sample_id": sample_id, "utc": row["updated_utc"], "revision": row["revision"], "changes": changes}) + "\n")
        return row

    def _write(self, rows: dict[str, dict[str, str]]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            for key in sorted(rows):
                writer.writerow(rows[key])
        os.replace(tmp, self.csv_path)

    def training_rows(self, marker: str, archive_groups: dict[str, str]) -> list[dict[str, str]]:
        """Reviewed archive annotations for one marker, in the template's column format for train_severity.py."""
        out = []
        for row in self.load().values():
            if row["status"] != "reviewed" or row["source"] != "archive" or row["marker"] != marker:
                continue
            out.append({"image_id": row["sample_id"], "relative_path": row["relative_path"], "marker": row["marker"],
                        "source_folder_group": archive_groups.get(row["sample_id"], ""), "animal_id": row["animal_id"],
                        "cornea_id": row["cornea_id"], "field_id": row["field_id"], "severity_label": row["severity_label"],
                        "annotator": row["annotator"], "annotation_date": row["updated_utc"][:10], "notes": row["notes"]})
        return sorted(out, key=lambda r: r["relative_path"])

    def write_training_csv(self, marker: str, archive_groups: dict[str, str]) -> Path:
        path = self.directory / f"severity_labels_for_training_{marker.replace('-', '').lower()}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=TRAINING_FIELDS)
            writer.writeheader()
            writer.writerows(self.training_rows(marker, archive_groups))
        return path
