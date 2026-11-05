"""Derived Nucleus manifests: groups, labels, fold-specific augmentation index (read-only on images).

    python scripts/nucleus_manifests.py

Writes (all derived from nucleus_image_manifest.csv, nucleus_labels.csv, nucleus_split_manifest.csv and
nucleus_augmentation_manifest.csv - re-run after any of them changes):
  datasets/Nucleus/manifests/nucleus_group_manifest.csv              one row per leakage group (independence unit)
  datasets/Nucleus/manifests/nucleus_label_manifest.csv              one row per unique primary image: label status
  datasets/Nucleus/manifests/nucleus_fold_augmentation_index.csv     which saved augmented files belong to each CV fold's
                                                                     TRAINING portion (validation parents never appear)
  datasets/Nucleus/augmented/final_train/<class>/                    created (empty unless verified labels exist)
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import NUCLEUS_ROOT, SEVERITY_CLASSES  # noqa: E402
from cornea_ml.nucleus.inventory import read_csv, write_csv  # noqa: E402
from cornea_ml.nucleus.tasks import verified_labels  # noqa: E402

MAN = NUCLEUS_ROOT / "manifests"


def group_manifest(rows, labels_by_id):
    groups = defaultdict(list)
    for r in rows:
        if r["scope"] == "primary":
            groups[r["leakage_group"]].append(r)
    out = []
    for g, members in sorted(groups.items()):
        uniq = [m for m in members if m["duplicate_role"] == "representative"]
        specimens = sorted({(labels_by_id.get(m["image_id"], {}).get("specimen_id") or m.get("specimen_id") or "").strip()
                            for m in uniq} - {""})
        relations = sorted({m["relation"] for m in members if m["relation"]} |
                           ({"near_duplicate_family"} if any(m["near_duplicate_group"] for m in members) else set()))
        out.append({
            "leakage_group": g, "n_files": len(members), "n_unique_images": len(uniq),
            "image_ids": ";".join(m["image_id"] for m in uniq), "filenames": ";".join(m["filename"] for m in members),
            "experimental_condition": ";".join(sorted({m["condition"] for m in members})),
            "magnifications": ";".join(sorted({m["magnification"] for m in members})),
            "acquisition_group": ";".join(sorted({m["acquisition_group"] for m in members})),
            "relations": ";".join(relations) or "single image",
            "specimen_ids": ";".join(specimens) or "not recorded",
            "model_eligible_condition_pilot": any(m["model_eligible"] == "True" for m in members),
            "independence_note": ("files in this group are one biological/acquisition sample; never split across folds"
                                  if len(members) > 1 else "independent of other groups as far as recorded metadata shows"),
        })
    return out


def label_manifest(rows, label_rows):
    verified = verified_labels(label_rows)
    by_id = {r["image_id"]: r for r in label_rows}
    out = []
    for r in rows:
        if r["scope"] != "primary" or r["duplicate_role"] != "representative":
            continue
        lab = by_id.get(r["image_id"], {})
        value = (lab.get("severity_label") or "").strip()
        if r["image_id"] in verified:
            status = "verified"
        elif value and value not in SEVERITY_CLASSES:
            status = "invalid value"
        elif value:
            status = "unverified (annotator or date missing)"
        else:
            status = "unlabelled"
        out.append({"image_id": r["image_id"], "relative_path": r["relative_path"], "leakage_group": r["leakage_group"],
                    "magnification": r["magnification"], "experimental_condition_not_severity": r["condition"],
                    "severity_label": value, "label_status": status, "annotator": lab.get("annotator", ""),
                    "annotation_date": lab.get("annotation_date", ""), "confidence": lab.get("confidence", ""),
                    "specimen_id": lab.get("specimen_id", ""),
                    "label_source": "nucleus_labels.csv (expert)" if status == "verified" else "none",
                    "eligible_for_severity": r["standard_export"] == "True"})
    return out


def fold_index(split_rows, aug_rows):
    by_parent = defaultdict(list)
    for a in aug_rows:
        by_parent[a["parent_image_id"]].append(a)
    folds = defaultdict(set)
    all_ids = {s["image_id"] for s in split_rows}
    for s in split_rows:
        folds[(s["repeat_seed"], s["outer_fold"])].add(s["image_id"])
    out = []
    for (seed, fold), val_ids in sorted(folds.items(), key=lambda kv: (int(kv[0][0]), int(kv[0][1]))):
        val_groups = {s["leakage_group"] for s in split_rows if s["repeat_seed"] == seed and s["outer_fold"] == fold}
        for pid in sorted(all_ids - val_ids):
            for a in by_parent.get(pid, []):
                assert a["parent_group_id"] not in val_groups, "augmented derivative of a validation group in training"
                out.append({"repeat_seed": seed, "outer_fold": fold, "role": "training-only augmented view",
                            "generated_file": a["generated_file"], "parent_image_id": pid, "parent_group_id": a["parent_group_id"],
                            "label_kind": a["label_kind"], "class": a["verified_class"], "transform": a["transform"]})
    return out


def main() -> int:
    rows = read_csv(MAN / "nucleus_image_manifest.csv")
    label_rows = read_csv(NUCLEUS_ROOT / "annotations" / "nucleus_labels.csv")
    gm = group_manifest(rows, {r["image_id"]: r for r in label_rows})
    write_csv(MAN / "nucleus_group_manifest.csv", gm, list(gm[0]))
    lm = label_manifest(rows, label_rows)
    write_csv(MAN / "nucleus_label_manifest.csv", lm, list(lm[0]))
    split_rows = read_csv(MAN / "nucleus_split_manifest.csv")
    aug_rows = read_csv(MAN / "nucleus_augmentation_manifest.csv")
    fi = fold_index(split_rows, [a for a in aug_rows if a["training_only"] == "True" and a["label_kind"] != "unlabelled_preview"])
    write_csv(MAN / "nucleus_fold_augmentation_index.csv", fi,
              ["repeat_seed", "outer_fold", "role", "generated_file", "parent_image_id", "parent_group_id", "label_kind", "class", "transform"])
    ft = NUCLEUS_ROOT / "augmented" / "final_train"
    n_verified = sum(1 for r in lm if r["label_status"] == "verified")
    for c in SEVERITY_CLASSES:
        (ft / c).mkdir(parents=True, exist_ok=True)
        keep = ft / c / ".gitkeep"
        if not any(p.name != ".gitkeep" for p in (ft / c).iterdir()):
            keep.touch()
    (ft / "README.md").write_text(
        "# final_train (severity)\n\nTraining-only augmented views of **expert-verified** severity-labelled originals, one folder per class "
        "(`Control < Mild < Moderate < Severe`), written by `scripts/nucleus_augment.py`.\n\n"
        f"Verified severity labels at the last refresh: **{n_verified}**. Folders stay empty until experts complete "
        "`../../annotations/nucleus_labels.csv`; no class data is ever generated from conditions, filenames or model output.\n",
        encoding="utf-8")
    print(f"groups {len(gm)} | label rows {len(lm)} (verified {n_verified}) | fold-augmentation rows {len(fi)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
