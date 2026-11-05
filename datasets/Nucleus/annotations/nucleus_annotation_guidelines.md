# Nucleus severity annotation guidelines (for the supervising expert)

**Goal:** a reference-standard grade of corneal endothelial damage for each unique Nucleus (DAPI) image on the ordered
scale **Control < Mild < Moderate < Severe**. These grades are the only labels the models may learn from. Nothing is
inferred from folder names, experimental condition, magnification, filenames or model output.

## Files

| File | Use |
|---|---|
| `nucleus_expert_annotation_sheet.xlsx` | **Fill this.** Sheet *Annotations*: 81 rows with thumbnails and dropdowns. Sheets *Questions* and *Specimens*: please answer. |
| `contact_sheets/annotation_page_01..07.jpg` | Large numbered thumbnails (No. = `sheet_no` in the workbook). Auto-contrast for display only. |
| `nucleus_annotation_template.csv` | Same rows as CSV, if Excel is not convenient. |
| `nucleus_labels.csv` | Internal file the pipeline reads. The importer writes it; do not edit by hand. |

## How to grade

1. Fill only the yellow columns: `expert_severity`, `annotator`, `annotation_date` (YYYY-MM-DD), `confidence`
   (low/medium/high), `disagreement_flag` (yes/no), `specimen_id` (cornea ID if known), `comments`.
2. A row is a **verified label** only with `expert_severity` + `annotator` + `annotation_date`.
3. `experimental_condition_not_severity` is context, not a grade. A treated cornea can be Mild or Severe; an untreated
   one is not automatically Control unless you confirm it.
4. Leave `expert_severity` blank for images that should not be graded (out of focus, wrong layer, non-standard export)
   and give the reason in `comments`.
5. Byte-identical copies (`identical_copies`) and near-identical re-acquisitions (same `leakage_group`) are one field:
   they must receive the same grade. The importer refuses conflicting grades within one group.
6. If grading is per cornea, give every image of that cornea the same `specimen_id` and grade, and say so in Q5.
7. Ideally two graders work independently. Mark `disagreement_flag = yes` where they differ; those rows are kept but
   not used for training until adjudicated.
8. Write the criteria once (Q10), e.g. nuclear density loss, size/shape variation, pyknosis, fragmentation,
   chromatin condensation, and apply them consistently.

## Minimum needed to train tomorrow

Every class needs **at least 2 independent groups** (different fields, not duplicates). Five or more per class is
recommended. Cornea IDs (`specimen_id`) are strongly recommended. Without them, validation can separate only
duplicate families and not corneas, and the results must be reported as a feasibility pilot.

## Questions that decide the study design (sheet *Questions*)

1. Which images/specimens are Control?
2. Which are Mild?
3. Which are Moderate?
4. Which are Severe?
5. Is severity assigned per specimen (cornea) or per image/field?
6. Which magnification is the approved comparison view (40X, 63X, both)? Exclude 10X/20X?
7. Are MIP images independent observations or derived representations? (The H1 `_MIP.jpg` files are byte-identical to
   their non-MIP exports.)
8. Which cornea does each image come from? (The slide deck reports 1-3 corneas per condition.)
9. What is the experimental condition of the H1 series (imaged 2026-09-24, 13:06-14:27, one session)?
10. Which nuclear criteria define each grade?
11. Should non-standard exports (PNG crops, the 2082x1410 RGB export, the TIFF) be graded? Can the CZI originals of
    the 7-day series be shared (they contain pixel size)?

## Returning the sheet

```powershell
.\.venv_app\Scripts\python.exe scripts\nucleus_import_annotations.py <returned.xlsx> --dry-run
.\.venv_app\Scripts\python.exe scripts\nucleus_import_annotations.py <returned.xlsx>            # add --per-specimen if Q5 = per cornea
```

Exit code 0 means the labels merged and the severity gate passed. 2 means they merged but a class still has fewer than 2 groups. 1 means a validation error, with nothing written.
