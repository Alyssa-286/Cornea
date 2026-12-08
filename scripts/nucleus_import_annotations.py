"""Validate an expert-returned annotation sheet and merge it into datasets/Nucleus/annotations/nucleus_labels.csv.

Accepts the workbook produced by ``scripts/nucleus_annotation_pack.py`` (sheet "Annotations") or the template CSV.
nucleus_labels.csv stays the single source every training entry point reads (``cornea_ml.nucleus.tasks``).

Checks (any ERROR aborts the merge; nothing is written):
  * every image_id exists in nucleus_labels.csv;
  * expert_severity is exactly one of Control / Mild / Moderate / Severe (case and spaces normalised);
  * a graded row names an annotator and a valid YYYY-MM-DD date (Excel dates accepted);
  * confidence in {low, medium, high}; disagreement_flag in {yes, no};
  * images in one duplicate/near-duplicate leakage group get the same grade (one field cannot have two grades);
  * with --per-specimen: all images sharing a specimen_id get the same grade;
  * an existing different label in nucleus_labels.csv is never overwritten unless --overwrite.

Rows flagged disagreement_flag=yes are imported with the grade moved into ``notes`` (not a verified label) unless
--accept-disagreements. A timestamped backup of nucleus_labels.csv is written before any change.

After the merge, the script reports the severity gate (>= 2 independent groups per class) using the same code as
training. Nothing is inferred: blank grades stay blank.

Usage:
  python scripts/nucleus_import_annotations.py datasets/Nucleus/annotations/nucleus_expert_annotation_sheet.xlsx --dry-run
  python scripts/nucleus_import_annotations.py <returned.xlsx|.csv> [--per-specimen] [--overwrite]
Exit codes: 0 merged (or dry run clean), 1 validation errors, 2 merged but severity gate still blocked.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import SEVERITY_CLASSES  # noqa: E402
from cornea_ml.nucleus import tasks  # noqa: E402

LABELS = ROOT / "datasets" / "Nucleus" / "annotations" / "nucleus_labels.csv"
REPORT = ROOT / "datasets" / "Nucleus" / "annotations" / "nucleus_annotation_import_report.json"
CONF = {"low", "medium", "high"}
CANON = {c.lower(): c for c in SEVERITY_CLASSES}


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (dt.datetime, dt.date)):
        return v.strftime("%Y-%m-%d")
    return str(v).strip()


def read_sheet(path: Path) -> list[dict[str, str]]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        from openpyxl import load_workbook
        wb = load_workbook(path, data_only=True, read_only=True)
        ws = wb["Annotations"] if "Annotations" in wb.sheetnames else wb.active
        it = ws.iter_rows(values_only=True)
        header = [_s(h) for h in next(it)]
        rows = [{h: _s(v) for h, v in zip(header, vals) if h} for vals in it]
        return [r for r in rows if r.get("image_id")]
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return [{k: _s(v) for k, v in r.items() if k} for r in csv.DictReader(fh) if (r.get("image_id") or "").strip()]


def normalise_date(v: str) -> str | None:
    v = v.strip()
    for fmt in ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(v, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def validate(sheet: list[dict[str, str]], labels: list[dict[str, str]], per_specimen: bool, overwrite: bool,
             accept_disagreements: bool) -> tuple[list[str], list[str], dict[str, dict[str, str]]]:
    errors, warnings = [], []
    by_id = {r["image_id"]: r for r in labels}
    updates: dict[str, dict[str, str]] = {}
    seen = set()
    for n, r in enumerate(sheet, start=2):
        iid = r["image_id"]
        where = f"row {n} ({iid})"
        if iid not in by_id:
            errors.append(f"{where}: unknown image_id")
            continue
        if iid in seen:
            errors.append(f"{where}: image_id appears twice")
            continue
        seen.add(iid)
        raw = r.get("expert_severity", r.get("severity_label", ""))
        sev = CANON.get(raw.lower().strip(), None) if raw else ""
        if raw and sev is None:
            errors.append(f"{where}: expert_severity {raw!r} is not one of {', '.join(SEVERITY_CLASSES)}")
            continue
        annot = r.get("annotator", "")
        date_raw = r.get("annotation_date", "")
        date = normalise_date(date_raw) if date_raw else ""
        if date_raw and date is None:
            errors.append(f"{where}: annotation_date {date_raw!r} is not a date (use YYYY-MM-DD)")
            continue
        if sev and (not annot or not date):
            errors.append(f"{where}: grade {sev} needs both annotator and annotation_date")
            continue
        conf = r.get("confidence", "").lower()
        if conf and conf not in CONF:
            errors.append(f"{where}: confidence {conf!r} not in low/medium/high")
            continue
        flag = r.get("disagreement_flag", "").lower()
        if flag and flag not in ("yes", "no"):
            errors.append(f"{where}: disagreement_flag {flag!r} not yes/no")
            continue
        comments = r.get("comments", r.get("notes", ""))
        if sev and flag == "yes" and not accept_disagreements:
            warnings.append(f"{where}: disagreement flagged - grade {sev} kept in notes, not used for training")
            comments = (f"[UNADJUDICATED grade: {sev}] " + comments).strip()
            sev = ""
        upd = {"severity_label": sev, "annotator": annot, "annotation_date": date or "",
               "confidence": conf, "specimen_id": r.get("specimen_id", ""), "notes": comments}
        old = by_id[iid]
        if old.get("severity_label") and sev and old["severity_label"] != sev and not overwrite:
            errors.append(f"{where}: existing label {old['severity_label']} differs from {sev} (use --overwrite after review)")
            continue
        if any(upd[k] for k in upd):
            updates[iid] = upd

    # consistency inside leakage groups and (optionally) specimens
    merged = {iid: (updates.get(iid, {}).get("severity_label") or by_id[iid].get("severity_label", "")) for iid in by_id}
    by_group: dict[str, set[str]] = defaultdict(set)
    for iid, sev in merged.items():
        if sev:
            by_group[by_id[iid]["leakage_group"]].add(sev)
    for g, sevs in by_group.items():
        if len(sevs) > 1:
            errors.append(f"leakage group {g} (same/near-identical field) has conflicting grades {sorted(sevs)}")
    spec = {iid: (updates.get(iid, {}).get("specimen_id") or by_id[iid].get("specimen_id", "")) for iid in by_id}
    by_spec: dict[str, set[str]] = defaultdict(set)
    for iid, sev in merged.items():
        if sev and spec[iid]:
            by_spec[spec[iid]].add(sev)
    for s_id, sevs in by_spec.items():
        if len(sevs) > 1:
            msg = f"specimen {s_id} has different grades {sorted(sevs)}"
            (errors if per_specimen else warnings).append(msg + ("" if per_specimen else " (allowed: per-image grading)"))
    graded = [iid for iid, s in merged.items() if s]
    if graded and not any(spec[i] for i in graded):
        warnings.append("no specimen_id on any graded image: validation can only separate duplicate families, "
                        "not corneas (state this as a limitation)")
    return errors, warnings, updates


def gate(labels_path: Path) -> list[str]:
    manifest = tasks.read_csv(tasks.MANIFEST)
    pool = tasks.severity_pool(manifest)
    ids = {r["image_id"] for r in pool}
    lab = {k: v for k, v in tasks.verified_labels(tasks.read_csv(labels_path)).items() if k in ids}
    return tasks.severity_problems(pool, lab)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sheet", type=Path)
    ap.add_argument("--labels", type=Path, default=LABELS)
    ap.add_argument("--report", type=Path, default=REPORT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--per-specimen", action="store_true", help="grades are per cornea: enforce one grade per specimen_id")
    ap.add_argument("--overwrite", action="store_true", help="replace existing different labels (after review)")
    ap.add_argument("--accept-disagreements", action="store_true")
    a = ap.parse_args(argv)

    with a.labels.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = list(reader.fieldnames or [])
        labels = list(reader)
    sheet = read_sheet(a.sheet)
    errors, warnings, updates = validate(sheet, labels, a.per_specimen, a.overwrite, a.accept_disagreements)
    for w in warnings:
        print("WARNING", w)
    for e in errors:
        print("ERROR  ", e)
    counts: dict[str, int] = defaultdict(int)
    for u in updates.values():
        if u["severity_label"]:
            counts[u["severity_label"]] += 1
    print(f"sheet rows: {len(sheet)}; rows with expert input: {len(updates)}; grades: {dict(counts)}")
    report = {"sheet": str(a.sheet), "checked_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
              "errors": errors, "warnings": warnings, "graded_rows_by_class": dict(counts), "dry_run": a.dry_run}
    if errors:
        print(f"IMPORT REFUSED: {len(errors)} error(s); nucleus_labels.csv unchanged")
        report["status"] = "refused"
        a.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 1
    if a.dry_run:
        print("DRY RUN OK: no file written")
        return 0

    backup = a.labels.parent / "backups" / f"nucleus_labels.{report['checked_utc']}.csv"
    backup.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.labels, backup)
    for r in labels:
        u = updates.get(r["image_id"])
        if u:
            for k, v in u.items():
                if k in fields and v:  # blank cells never erase existing entries
                    r[k] = v
    tmp = a.labels.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(labels)
    tmp.replace(a.labels)
    problems = gate(a.labels)
    report.update(status="merged", backup=str(backup.relative_to(ROOT)) if backup.is_relative_to(ROOT) else str(backup),
                  severity_gate="blocked" if problems else "ok", gate_problems=problems)
    a.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"MERGED into {a.labels} (backup {backup.name})")
    if problems:
        print("SEVERITY GATE BLOCKED:")
        for p in problems:
            print("  -", p)
        return 2
    print("SEVERITY GATE OK. Next: python scripts/nucleus_augment.py; python scripts/nucleus_manifests.py; "
          "python hpc/nucleus/scripts/validate_dataset.py --task severity --out runs/local_validation.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
