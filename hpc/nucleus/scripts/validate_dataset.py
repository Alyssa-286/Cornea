"""Stage 01: validate the Nucleus dataset on the cluster before any compute is spent.

    python hpc/nucleus/scripts/validate_dataset.py --task severity --out runs_hpc/dataset_validation.json

Checks: every primary manifest file exists with the recorded SHA-256 and decodes; label file values are valid; the
task's rows/groups load and (for severity) every class has enough independent groups; fold construction is leakage
free. Exit 0 = ready, 2 = severity blocked by missing expert labels (expected until annotation is done), 1 = error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import DATASETS, SEVERITY_CLASSES  # noqa: E402
from cornea_ml.nucleus.imaging import open_image  # noqa: E402
from cornea_ml.nucleus.inventory import read_csv  # noqa: E402
from cornea_ml.nucleus.tasks import LABELS, MANIFEST, TaskBlocked, load_task  # noqa: E402


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["severity", "condition"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    report: dict = {"task": args.task, "errors": [], "warnings": []}
    rows = read_csv(MANIFEST)
    primary = [r for r in rows if r["scope"] == "primary"]
    missing, bad_hash, undecodable = [], [], []
    for r in primary:
        p = DATASETS / r["relative_path"]
        if not p.is_file():
            missing.append(r["relative_path"]); continue
        if sha(p) != r["sha256"]:
            bad_hash.append(r["relative_path"]); continue
        try:
            open_image(p)
        except Exception as exc:  # noqa: BLE001
            undecodable.append(f"{r['relative_path']}: {exc}")
    report["manifest"] = {"rows": len(rows), "primary_files": len(primary), "missing": missing, "sha256_mismatch": bad_hash,
                          "undecodable": undecodable, "manifest_sha256": sha(MANIFEST)}
    if missing or bad_hash or undecodable:
        report["errors"].append("dataset files missing/corrupt - re-transfer the bundle and verify SHA256SUMS")

    labels = read_csv(LABELS) if LABELS.is_file() else []
    invalid = [f"{r['image_id']}: {r['severity_label']!r}" for r in labels if r.get("severity_label", "").strip()
               and r["severity_label"].strip() not in SEVERITY_CLASSES]
    unsigned = [r["image_id"] for r in labels if r.get("severity_label", "").strip() in SEVERITY_CLASSES
                and not (r.get("annotator", "").strip() and r.get("annotation_date", "").strip())]
    report["labels"] = {"rows": len(labels), "labels_sha256": sha(LABELS) if LABELS.is_file() else None, "invalid_values": invalid,
                        "labels_without_annotator_or_date": unsigned}
    if invalid:
        report["errors"].append("label file contains values other than Control/Mild/Moderate/Severe")
    if unsigned:
        report["warnings"].append(f"{len(unsigned)} labels lack annotator/date and are NOT counted as verified")

    status = 0
    try:
        task = load_task(args.task)
        from sklearn.model_selection import StratifiedGroupKFold
        import numpy as np
        leaks = 0
        for s in args.seeds:
            for tr, va in StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=s).split(np.zeros(len(task.y)), task.y, task.groups):
                leaks += bool(set(task.groups[tr]) & set(task.groups[va]))
        min_groups = min(task.group_counts().values())
        report["task_status"] = {"ready": True, "n_originals": len(task.rows), "class_counts": task.class_counts(),
                                 "groups_per_class": task.group_counts(), "notes": task.notes, "fold_group_leaks": leaks}
        if leaks:
            report["errors"].append("group leakage in fold construction")
        report["recommended_outer_folds"] = max(2, min(args.folds, min_groups))
        if min_groups < args.folds:
            report["warnings"].append(f"smallest class has {min_groups} groups < {args.folds} folds: some validation folds will miss "
                                      f"that class; protocol rule: set outer_folds: {report['recommended_outer_folds']} in "
                                      "hpc/nucleus/config/nucleus_experiment.yaml before stage 02")
        print(f"RECOMMENDED outer_folds: {report['recommended_outer_folds']}")
    except TaskBlocked as exc:
        report["task_status"] = {"ready": False, "problems": exc.problems, "verified_labels": len(exc.verified),
                                 "verified_by_class": dict(Counter(exc.verified.values())), "eligible_unique_images": exc.eligible}
        status = 2
    if report["errors"]:
        status = 1
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("task", "errors", "warnings", "task_status")}, indent=1))
    print({0: "DATASET OK", 1: "DATASET INVALID", 2: "TASK BLOCKED (expert severity labels insufficient)"}[status])
    return status


if __name__ == "__main__":
    sys.exit(main())
