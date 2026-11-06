"""Build the expert annotation pack for four-class Nucleus severity (Control < Mild < Moderate < Severe).

Writes (inputs are read-only; existing expert entries in nucleus_labels.csv are carried over, never invented):

  datasets/Nucleus/annotations/nucleus_annotation_template.csv     one row per unique image (81), expert columns blank
  datasets/Nucleus/annotations/nucleus_expert_annotation_sheet.xlsx  same rows + thumbnails + dropdowns + questions
  datasets/Nucleus/annotations/contact_sheets/annotation_page_XX.jpg  numbered, ID-labelled thumbnails (12 per page)

The expert returns the .xlsx (or the .csv); ``scripts/nucleus_import_annotations.py`` validates it and merges it
into ``annotations/nucleus_labels.csv``, the single file every training entry point reads.

No severity value is proposed or pre-filled. The ``experimental_condition`` column is context only and is NOT a
severity grade.

Usage:  python scripts/nucleus_annotation_pack.py
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
NUC = ROOT / "datasets" / "Nucleus"
DATASETS = ROOT / "datasets"
LABELS = NUC / "annotations" / "nucleus_labels.csv"
MANIFEST = NUC / "manifests" / "nucleus_image_manifest.csv"
CZI = NUC / "manifests" / "nucleus_czi_metadata.csv"
OUT_DIR = NUC / "annotations"
SHEETS = OUT_DIR / "contact_sheets"

SEVERITY = ["Control", "Mild", "Moderate", "Severe"]
CONFIDENCE = ["low", "medium", "high"]
YESNO = ["no", "yes"]

TEMPLATE_FIELDS = [
    "sheet_no", "image_id", "original_file", "relative_path", "identical_copies", "specimen_id", "acquisition_group",
    "experimental_condition_not_severity", "magnification", "pixel_size_um", "acquisition_datetime", "mip_status",
    "leakage_group", "model_eligible", "exclusion_reason", "proposed_severity", "expert_severity", "annotator",
    "annotation_date", "confidence", "disagreement_flag", "image_quality_expert", "reason_if_disagrees_with_candidate",
    "comments",
]
EXPERT_FIELDS = ["specimen_id", "expert_severity", "annotator", "annotation_date", "confidence", "disagreement_flag",
                 "image_quality_expert", "reason_if_disagrees_with_candidate", "comments"]
PROVISIONAL = ROOT / "reports" / "NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv"
CRITERIA = [
    ("Scale", "CONTROL < MILD < MODERATE < SEVERE (ordered). Use INSUFFICIENT in comments if the image cannot be graded."),
    ("Published reference (Kinoshita 2014, JCS)", "Human clinical ECD bands: normal >= 2000 cells/mm2; grade 1 1000-2000; grade 2 "
     "500-1000; grade 3 < 500 without edema; grade 4 bullous keratopathy. Needs calibrated density; human in-vivo thresholds."),
    ("Published reference (Li 2025, CEE-System)", "Five functional grades combining cell density with the single-cell Xin-Value; "
     "requires cell-boundary segmentation (not available from a nuclear stain)."),
    ("Signs visible in DAPI images", "nuclear density loss / wider spacing (cell loss and enlargement), nucleus-free gaps, nuclear size "
     "variation, irregular nuclei, condensed (pyknotic) nuclei, nuclear fragments."),
    ("Not visible in DAPI images", "cell borders, hexagonality, ZO-1/PAMR junction integrity, Descemet's membrane exposure."),
    ("Automated candidate", "Rule-based provisional grade (rubric nucleus-provisional-rubric-1.0, docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md). "
     "It is in the sheet 'Automated candidates'. Please grade first, then compare, and record the reason for any disagreement."),
]

QUESTIONS = [
    ("Q1", "Which images (or specimens) are Control?"),
    ("Q2", "Which images (or specimens) are Mild?"),
    ("Q3", "Which images (or specimens) are Moderate?"),
    ("Q4", "Which images (or specimens) are Severe?"),
    ("Q5", "Is severity assigned per specimen (cornea) or per image/field? If per specimen, please fill specimen_id "
           "for every image so all images of one cornea get the same grade."),
    ("Q6", "Which magnification is the approved comparison view (40X, 63X, both)? Should images at other "
           "magnifications (10X/20X) be excluded from grading?"),
    ("Q7", "Are MIP (maximum-intensity projection) images independent observations or derived representations of "
           "the same z-stack? (Our audit found the H1 *_MIP.jpg files byte-identical to their non-MIP exports.)"),
    ("Q8", "Which cornea does each image come from? The slide deck reports 1-3 corneas per condition; without "
           "cornea IDs the evaluation cannot be separated by specimen."),
    ("Q9", "What is the experimental condition of the 'H1' series (deekshaakka, imaged 2026-09-24)? "
           "1-day hypothermia is suggested by the archive folder names but not documented."),
    ("Q10", "Which nuclear criteria define each grade (e.g. density loss, size variation, pyknosis, fragmentation, "
            "irregular shape)? A short written rubric lets the grades be reproduced."),
    ("Q11", "Should images that are not standard exports (PNG crops, the RGB 2082x1410 export, the TIFF) be graded? "
            "Original CZI files for the 7-day series would let us recover pixel size."),
]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_rows() -> list[dict[str, str]]:
    labels = read_csv(LABELS)
    manifest = read_csv(MANIFEST)
    czi = {r["image_id"]: r for r in read_csv(CZI) if r.get("image_id") and r["is_mip_czi"] == "False"}
    by_id = {r["image_id"]: r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative"}
    copies: dict[str, list[str]] = {}
    for r in manifest:
        if r["scope"] == "primary" and r["duplicate_role"] == "exact_duplicate_copy" and r["parent_image_id"]:
            copies.setdefault(r["parent_image_id"], []).append(r["filename"])
    rows = []
    for i, lab in enumerate(labels, start=1):
        m = by_id.get(lab["image_id"], {})
        c = czi.get(lab["image_id"], {})
        mip = "MIP" if m.get("is_mip") == "True" else "non-MIP"
        if copies.get(lab["image_id"]):
            mip += " (identical MIP copy exists)" if any("_MIP" in f for f in copies[lab["image_id"]]) else ""
        rows.append({
            "sheet_no": str(i),
            "image_id": lab["image_id"],
            "original_file": lab["filename"],
            "relative_path": lab["relative_path"],
            "identical_copies": "; ".join(copies.get(lab["image_id"], [])),
            "specimen_id": lab.get("specimen_id", ""),
            "acquisition_group": lab["acquisition_group"],
            "experimental_condition_not_severity": lab["condition"],
            "magnification": lab["magnification"],
            "pixel_size_um": c.get("pixel_size_um_x", ""),
            "acquisition_datetime": c.get("acquisition_datetime", ""),
            "mip_status": mip,
            "leakage_group": lab["leakage_group"],
            "model_eligible": m.get("standard_export", ""),
            "exclusion_reason": m.get("exclusion_reason", ""),
            "proposed_severity": "",
            # carry over genuine expert entries only
            "expert_severity": lab.get("severity_label", ""),
            "annotator": lab.get("annotator", ""),
            "annotation_date": lab.get("annotation_date", ""),
            "confidence": lab.get("confidence", ""),
            "disagreement_flag": "",
            "image_quality_expert": "",
            "reason_if_disagrees_with_candidate": "",
            "comments": lab.get("notes", ""),
        })
    return rows


def display_image(rel: str, size: int) -> Image.Image:
    """Display-only rendering (auto-contrast); never used as model input."""
    path = DATASETS / rel
    with Image.open(path) as im:
        im = im.convert("RGB")
        im = ImageOps.autocontrast(im, cutoff=0.5)
        im.thumbnail((size, size))
        canvas = Image.new("RGB", (size, size), (0, 0, 0))
        canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return canvas


def _font(size: int):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheets(rows: list[dict[str, str]], per_page: int = 12, tile: int = 360) -> list[Path]:
    SHEETS.mkdir(parents=True, exist_ok=True)
    for old in SHEETS.glob("annotation_page_*.jpg"):
        old.unlink()
    cols, label_h = 4, 70
    f_big, f_small = _font(26), _font(15)
    out = []
    for p in range(0, len(rows), per_page):
        chunk = rows[p:p + per_page]
        nrows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, 60 + nrows * (tile + label_h)), "white")
        d = ImageDraw.Draw(sheet)
        d.text((10, 15), f"Nucleus annotation sheet - page {p // per_page + 1}  (display auto-contrast; grade in the .xlsx "
                         f"by No./image_id)", fill="black", font=f_small)
        for k, r in enumerate(chunk):
            x, y = (k % cols) * tile, 60 + (k // cols) * (tile + label_h)
            try:
                sheet.paste(display_image(r["relative_path"], tile - 10), (x + 5, y))
            except Exception as exc:  # unreadable export: still list it
                d.text((x + 10, y + tile // 2), f"cannot render: {exc}"[:40], fill="red", font=f_small)
            d.text((x + 8, y + tile - 2), f"No. {r['sheet_no']}  {r['image_id']}", fill="black", font=f_big)
            d.text((x + 8, y + tile + 30), f"{r['original_file']}  [{r['magnification']}]"[:48], fill=(60, 60, 60),
                   font=f_small)
        path = SHEETS / f"annotation_page_{p // per_page + 1:02d}.jpg"
        sheet.save(path, quality=88)
        out.append(path)
    return out


def write_xlsx(rows: list[dict[str, str]], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    lines = [
        "Nucleus severity annotation - Control < Mild < Moderate < Severe",
        "",
        "1. Go to the 'Annotations' sheet. One row = one unique image (byte-identical copies are listed in 'identical_copies').",
        "2. Fill the YELLOW columns only: expert_severity (dropdown), annotator, annotation_date (YYYY-MM-DD), confidence,",
        "   disagreement_flag (yes if graders disagreed), specimen_id (cornea ID, if known) and comments (criteria used).",
        "3. A row counts as a verified label only with expert_severity + annotator + annotation_date.",
        "4. 'experimental_condition_not_severity' is context only. Please grade from the image and your criteria,",
        "   not from the condition, filename or magnification.",
        "5. Leave expert_severity empty for images that should not be graded, and say why in comments.",
        "6. Please answer the questions on the 'Questions' sheet - they decide how validation is grouped.",
        "7. Rows with disagreement_flag = yes are kept but not used for training until adjudicated.",
        "",
        "Thumbnails are auto-contrasted for display only. Full-size numbered pages: annotations/contact_sheets/.",
        "Return this file unchanged in structure; it is imported with scripts/nucleus_import_annotations.py.",
    ]
    for i, t in enumerate(lines, start=1):
        ins.cell(row=i, column=1, value=t).font = Font(bold=(i == 1), size=13 if i == 1 else 11)
    ins.column_dimensions["A"].width = 120

    ws = wb.create_sheet("Annotations")
    header = ["thumbnail"] + TEMPLATE_FIELDS
    ws.append(header)
    yellow = PatternFill("solid", fgColor="FFF2CC")
    grey = PatternFill("solid", fgColor="EDEDED")
    for c in range(1, len(header) + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(bold=True)
        cell.fill = yellow if header[c - 1] in EXPERT_FIELDS else grey
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    thumb = 150
    for i, r in enumerate(rows, start=2):
        ws.append([""] + [r[f] for f in TEMPLATE_FIELDS])
        ws.row_dimensions[i].height = thumb * 0.78
        for f in EXPERT_FIELDS:
            ws.cell(row=i, column=header.index(f) + 1).fill = yellow
        try:
            buf = io.BytesIO()
            display_image(r["relative_path"], thumb).save(buf, format="PNG")
            buf.seek(0)
            img = XLImage(buf)
            img.width = img.height = thumb
            ws.add_image(img, f"A{i}")
        except Exception:
            ws.cell(row=i, column=1, value="(not renderable)")
    widths = {"thumbnail": 22, "original_file": 30, "relative_path": 40, "identical_copies": 24, "comments": 40,
              "acquisition_group": 24, "experimental_condition_not_severity": 18, "exclusion_reason": 26}
    from openpyxl.utils import get_column_letter
    for c, name in enumerate(header, start=1):
        ws.column_dimensions[get_column_letter(c)].width = widths.get(name, 15)
    last = len(rows) + 1

    def dv(options: list[str], field: str) -> None:
        col = get_column_letter(header.index(field) + 1)
        v = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True,
                           showErrorMessage=True, errorTitle="Invalid value", error="Choose from the list")
        v.add(f"{col}2:{col}{last}")
        ws.add_data_validation(v)

    dv(SEVERITY, "expert_severity")
    dv(CONFIDENCE, "confidence")
    dv(YESNO, "disagreement_flag")
    dv(["good", "acceptable", "poor", "not gradable"], "image_quality_expert")

    crit = wb.create_sheet("Grading criteria")
    crit.append(["item", "criterion"])
    for item, text in CRITERIA:
        crit.append([item, text])
    crit.column_dimensions["A"].width = 38
    crit.column_dimensions["B"].width = 130
    for i in range(1, len(CRITERIA) + 2):
        crit.cell(row=i, column=2).alignment = Alignment(wrap_text=True, vertical="top")
    crit.cell(row=1, column=1).font = crit.cell(row=1, column=2).font = Font(bold=True)

    if PROVISIONAL.is_file():
        with PROVISIONAL.open(newline="", encoding="utf-8") as fh:
            prov = {r["image_id"]: r for r in csv.DictReader(fh)}
        cand = wb.create_sheet("Automated candidates")
        cand.append(["OPEN ONLY AFTER YOU HAVE GRADED - automated, provisional, NOT ground truth"])
        cand.cell(row=1, column=1).font = Font(bold=True, color="9A3412")
        cand.append(["sheet_no", "image_id", "original_file", "candidate_grade", "status", "confidence", "damage_points",
                     "nuclei_count", "rationale"])
        for r in rows:
            p = prov.get(r["image_id"], {})
            cand.append([int(r["sheet_no"]), r["image_id"], r["original_file"], p.get("candidate_grade", ""),
                         p.get("provisional_grade", ""), p.get("confidence", ""), p.get("damage_points", ""),
                         p.get("nuclei_count", ""), p.get("grading_rationale", "")])
        for c, w in zip("ABCDEFGHI", (8, 20, 30, 16, 24, 11, 13, 12, 120)):
            cand.column_dimensions[c].width = w

    q = wb.create_sheet("Questions")
    q.append(["id", "question", "answer (please fill)"])
    for qid, text in QUESTIONS:
        q.append([qid, text, ""])
    for c in range(1, 4):
        q.cell(row=1, column=c).font = Font(bold=True)
    q.column_dimensions["A"].width = 6
    q.column_dimensions["B"].width = 100
    q.column_dimensions["C"].width = 60
    for i in range(2, len(QUESTIONS) + 2):
        q.cell(row=i, column=2).alignment = Alignment(wrap_text=True, vertical="top")
        q.cell(row=i, column=3).fill = yellow

    groups: dict[str, int] = {}
    for r in rows:
        groups[r["acquisition_group"]] = groups.get(r["acquisition_group"], 0) + 1
    s = wb.create_sheet("Specimens")
    s.append(["acquisition_group", "unique_images", "corneas_in_this_group (please fill)", "cornea IDs (please fill)",
              "notes"])
    for g, n in sorted(groups.items()):
        s.append([g, n, "", "", ""])
    for c, w in zip("ABCDE", (34, 14, 32, 32, 50)):
        s.column_dimensions[c].width = w
    wb.save(path)


def main() -> int:
    rows = build_rows()
    if not rows:
        print(f"no rows: {LABELS} missing or empty", file=sys.stderr)
        return 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tpl = OUT_DIR / "nucleus_annotation_template.csv"
    with tpl.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=TEMPLATE_FIELDS)
        w.writeheader()
        w.writerows(rows)
    pages = contact_sheets(rows)
    xlsx = OUT_DIR / "nucleus_expert_annotation_sheet.xlsx"
    write_xlsx(rows, xlsx)
    filled = sum(1 for r in rows if r["expert_severity"])
    print(f"{len(rows)} rows ({filled} with an existing expert grade)")
    print(f"  {tpl.relative_to(ROOT)}")
    print(f"  {xlsx.relative_to(ROOT)}")
    print(f"  {len(pages)} contact-sheet pages in {SHEETS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
