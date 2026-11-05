"""Phase 2-3: annotation template, physical augmentation outputs and before/after sheets.

Usage (project root):
    .venv_app\\Scripts\\python.exe scripts/nucleus_augment.py [--policy standard8] [--seed 42]

Writes
  datasets/Nucleus/annotations/nucleus_labels.csv           (merged: existing expert labels are preserved)
  datasets/Nucleus/augmented/condition_pilot_train/<condition>/<parent_id>/*.jpg
  datasets/Nucleus/augmented/final_train/<severity>/<parent_id>/*.jpg  (only for VERIFIED severity labels)
  datasets/Nucleus/augmented/unlabeled_preview/<parent_id>/*.jpg       (H1 series, explicitly unlabelled)
  datasets/Nucleus/manifests/nucleus_augmentation_manifest.csv
  datasets/Nucleus/reports/contact_sheets/augmentation_*.jpg
Augmented copies are training-only derivatives and are never counted as independent samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cornea_ml.nucleus import DATASETS, NUCLEUS_ROOT, SEVERITY_CLASSES  # noqa: E402
from cornea_ml.nucleus.augment import CANONICAL_SIZE, CATALOGUE, POLICIES, apply_view, generate_views, view_seed  # noqa: E402
from cornea_ml.nucleus.imaging import display_stretch, nucleus_plane, open_image, plane_to_blue_image, preprocess  # noqa: E402
from cornea_ml.nucleus.inventory import _font, read_csv, write_csv  # noqa: E402

LABEL_FIELDS = ["image_id", "relative_path", "filename", "condition", "magnification", "acquisition_group", "leakage_group",
                "severity_label", "annotator", "annotation_date", "confidence", "specimen_id", "field_id",
                "condition_hint", "notes"]
AUG_FIELDS = ["generated_file", "parent_filename", "parent_relative_path", "parent_image_id", "parent_group_id", "label_kind",
              "verified_class", "transform", "transform_description", "realised_parameters", "seed", "training_only",
              "independent_sample", "resolution"]


def save_jpeg(plane: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plane_to_blue_image(plane).save(path, quality=95, subsampling=0)


def merge_labels(manifest: list[dict[str, str]], path: Path) -> list[dict[str, str]]:
    existing = {r["image_id"]: r for r in read_csv(path)} if path.is_file() else {}
    rows = []
    for r in manifest:
        if r["scope"] != "primary" or r["duplicate_role"] != "representative":
            continue
        old = existing.get(r["image_id"], {})
        hint = "untreated control cornea: candidate for 'Control' - requires expert confirmation" if r["condition"] == "Control" else ""
        rows.append({
            "image_id": r["image_id"], "relative_path": r["relative_path"], "filename": r["filename"], "condition": r["condition"],
            "magnification": r["magnification"], "acquisition_group": r["acquisition_group"], "leakage_group": r["leakage_group"],
            "severity_label": old.get("severity_label", ""), "annotator": old.get("annotator", ""),
            "annotation_date": old.get("annotation_date", ""), "confidence": old.get("confidence", ""),
            "specimen_id": old.get("specimen_id", ""), "field_id": old.get("field_id", "") or r.get("field_id", ""),
            "condition_hint": hint, "notes": old.get("notes", ""),
        })
    write_csv(path, rows, LABEL_FIELDS)
    return rows


def verified_labels(label_rows: list[dict[str, str]]) -> dict[str, str]:
    """A label counts only if it is one of the four classes AND names an annotator and a date."""
    out = {}
    for r in label_rows:
        lab = r.get("severity_label", "").strip()
        if lab in SEVERITY_CLASSES and r.get("annotator", "").strip() and r.get("annotation_date", "").strip():
            out[r["image_id"]] = lab
    return out


def before_after_sheet(pairs: list[tuple[np.ndarray, list[tuple[str, np.ndarray]]]], title: str, out: Path, tile: int = 170) -> None:
    cols = 1 + max(len(v) for _, v in pairs)
    head, lab = 36, 18
    sheet = Image.new("RGB", (cols * tile, head + len(pairs) * (tile + lab)), "white")
    d = ImageDraw.Draw(sheet)
    d.text((8, 8), title, fill="black", font=_font(17))
    f = _font(11)

    def tile_img(p: np.ndarray) -> Image.Image:
        b = np.uint8(display_stretch(p) * 255)  # display-only blue-cyan LUT (same as gallery thumbnails)
        return Image.fromarray(np.stack([b // 6, b // 2, b], axis=2)).resize((tile - 6, tile - 6), Image.Resampling.BOX)
    for i, (orig, views) in enumerate(pairs):
        y = head + i * (tile + lab)
        sheet.paste(tile_img(orig), (3, y + 3))
        d.text((4, y + tile), "ORIGINAL", fill="black", font=f)
        for j, (name, v) in enumerate(views, start=1):
            sheet.paste(tile_img(v), (j * tile + 3, y + 3))
            d.text((j * tile + 4, y + tile), name[:24], fill="black", font=f)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="standard8", choices=sorted(POLICIES))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = read_csv(NUCLEUS_ROOT / "manifests" / "nucleus_image_manifest.csv")
    labels = merge_labels(manifest, NUCLEUS_ROOT / "annotations" / "nucleus_labels.csv")
    verified = verified_labels(labels)
    by_id = {r["image_id"]: r for r in manifest}

    aug_root = NUCLEUS_ROOT / "augmented"
    for sub in ("condition_pilot_train", "final_train", "unlabeled_preview"):
        if (aug_root / sub).exists():
            shutil.rmtree(aug_root / sub)  # generated outputs only; regenerated deterministically below
    aug_rows: list[dict[str, str]] = []
    res = f"{CANONICAL_SIZE}x{CANONICAL_SIZE} JPEG q95 (DAPI plane in blue channel)"

    def emit(r: dict[str, str], folder: Path, label_kind: str, cls: str) -> list[tuple[str, np.ndarray]]:
        plane = preprocess(open_image(DATASETS / r["relative_path"]), CANONICAL_SIZE)
        shown = []
        for spec, arr, seed, realised in generate_views(plane, r["image_id"], args.policy, args.seed):
            target = folder / r["image_id"] / f"{r['image_id']}__{spec.name}.jpg"
            save_jpeg(arr, target)
            aug_rows.append({"generated_file": target.relative_to(DATASETS).as_posix(), "parent_filename": r["filename"],
                             "parent_relative_path": r["relative_path"], "parent_image_id": r["image_id"],
                             "parent_group_id": r["leakage_group"], "label_kind": label_kind, "verified_class": cls,
                             "transform": spec.name, "transform_description": spec.describe(),
                             "realised_parameters": json.dumps(realised), "seed": seed, "training_only": True,
                             "independent_sample": False, "resolution": res})
            shown.append((spec.name, arr))
        return [("orig", plane)] + shown

    # 1) Condition pilot (experimental-condition labels from documented folders; NOT severity)
    eligible = [r for r in manifest if r["model_eligible"] == "True"]
    pilot_examples = []
    for r in eligible:
        views = emit(r, aug_root / "condition_pilot_train" / r["condition"].replace("+", "_plus_"), "experimental_condition", r["condition"])
        if len(pilot_examples) < 6 and r["condition"] not in {x[0] for x in pilot_examples}:
            pilot_examples.append((r["condition"], views))
    # 2) Severity final_train: ONLY verified expert labels
    for image_id, cls in verified.items():
        emit(by_id[image_id], aug_root / "final_train" / cls, "verified_severity", cls)
    # 3) Unlabelled H1 preview
    h1 = [r for r in manifest if r["scope"] == "primary" and "/deekshaakka/" in r["relative_path"] and r["duplicate_role"] == "representative" and r["image_id"] not in verified]
    h1_examples = []
    for r in h1:
        views = emit(r, aug_root / "unlabeled_preview", "unlabelled_preview", "")
        if len(h1_examples) < 4:
            h1_examples.append(views)
    write_csv(NUCLEUS_ROOT / "manifests" / "nucleus_augmentation_manifest.csv", aug_rows, AUG_FIELDS)
    (aug_root / "README.md").write_text(
        "# Generated augmentation outputs (training-only derivatives)\n\n"
        "Regenerate with `scripts/nucleus_augment.py`. Every file is listed in `../manifests/nucleus_augmentation_manifest.csv` "
        "with its parent image, parent leakage group, transform and seed. Augmented files are **never** independent samples "
        "and are never used for validation or testing.\n\n"
        "- `condition_pilot_train/` - views of the 60 model-eligible originals, by experimental condition (NOT severity).\n"
        "- `final_train/<Control|Mild|Moderate|Severe>/` - created only for images with a verified expert severity label "
        f"(currently {len(verified)}).\n"
        "- `unlabeled_preview/` - H1 (deekshaakka) series; explicitly unlabelled, visual preview only.\n", encoding="utf-8")

    # ---- before/after and catalogue sheets
    sheets = NUCLEUS_ROOT / "reports" / "contact_sheets"
    before_after_sheet([(v[0][1], v[1:]) for _, v in pilot_examples], f"Condition-pilot training views ({args.policy}); rows = Control/Hypo/Hypo+Met/Met parents", sheets / "augmentation_before_after_condition_pilot.jpg")
    if h1_examples:
        before_after_sheet([(v[0][1], v[1:]) for v in h1_examples], "Unlabelled H1 preview views (not training data)", sheets / "augmentation_before_after_h1_preview.jpg")
    demo = preprocess(open_image(DATASETS / eligible[0]["relative_path"]), CANONICAL_SIZE)
    cat = [(s.name, apply_view(demo, s, view_seed(args.seed, "catalogue", s.name))[0]) for s in CATALOGUE]
    before_after_sheet([(demo, cat[:9]), (demo, cat[9:])], "Full transform catalogue (one original)", sheets / "augmentation_catalogue.jpg", tile=150)

    counts = Counter((r["label_kind"], r["verified_class"]) for r in aug_rows)
    summary = {"policy": args.policy, "views_per_image": len(POLICIES[args.policy]), "seed": args.seed,
               "generated_files": len(aug_rows), "by_kind_and_class": {f"{k}|{c}": v for (k, c), v in sorted(counts.items())},
               "condition_pilot_parents": len(eligible), "verified_severity_parents": len(verified),
               "unlabelled_preview_parents": len(h1), "date": date.today().isoformat()}
    (NUCLEUS_ROOT / "reports" / "nucleus_augmentation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
