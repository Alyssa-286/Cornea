# Nucleus four-class severity: master handoff (2026-11-06)

## Bottom line
- A real **four-class severity pipeline** (CONTROL / MILD / MODERATE / SEVERE / INSUFFICIENT_EVIDENCE) now exists: nucleus
  segmentation → measured indicators → documented rule → grade with rationale. It is served in CorneaScope.
- Its grades are **PROVISIONAL**. The cut-offs are project-specific, and no expert has graded any image.
- On our 81 images the rule finds **CONTROL 72 · MILD 5 · MODERATE 0 · SEVERE 0 · INSUFFICIENT 4**. The DAPI-only exports
  show almost no nuclear damage signal. The damage the lab describes (PAMR / ZO-1) is in channels these files don't contain.
- **No accuracy score is reported.** Without expert grades there is nothing to score against. A model trained on the rule's
  own output would only measure how well it copies the rule (circular), and with 0 MODERATE/SEVERE and 5 MILD examples a
  four-class model cannot be trained or evaluated at all.

## 1. Literature (details: `reports/NUCLEUS_SEVERITY_LITERATURE_REVIEW.md`)
| Source | Use |
|---|---|
| Kinoshita 2014 (JCS), PMID 24640787 | Published ECD bands (≥ 2000 / 1000-2000 / 500-1000 / < 500 / bullous keratopathy). Information only (human clinical; calibrated density for one series only) |
| Li 2025 (CEE-System, Xin-Value), doi:10.1038/s41746-025-02239-0 | Five functional grades; needs cell boundaries, so not computable from DAPI |
| Shimazaki 1996, doi:10.1136/bjo.80.1.69 | Abstract verified (mild vs severe histological damage). The 4-feature table quoted in the brief is **unverified** (scanned PDF) |
| Sierra 2023, doi:10.1364/BOE.477495 | Segmentation → morphometry method analogy |
| McMullen 2024, doi:10.1167/tvst.13.11.27 | Porcine, nucleic-acid dye, % injured cells: closest analogue |
| Ninotta 2026; Sagnial 2025 | Hoechst nuclear counting used for endothelial density, the basis for nuclear-count density |
| Cho 1999 | Nuclear condensation and fragmentation in endothelial apoptosis |
| Thanuja 2021 (same lab) | Hypothermia damages PAMR and ZO-1 (junctions), not shown by DAPI |

## 2. Grading system chosen (`docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md`)
Seven scale-free nuclear indicators (spacing index, spacing CV, nucleus-free gap fraction, nuclear area CV, irregular,
condensed, fragments), each scored by robust z against the untreated-control reference (leave-one-out). The point total maps
to a grade (0-1 / 2-4 / 5-7 / ≥ 8). Calibrated density is reported with the JCS band but not graded. The reasons are in the
protocol: no cell borders or junctions in these exports, published thresholds are human clinical, and pixel size is known
for one series only.

## 3. Dataset (`reports/NUCLEUS_SEVERITY_DATASET_ASSESSMENT.md`)
89 primary files → 81 unique; 77 duplicate families; DAPI channel only (measured); pixel size known for 17 (H1); 0 expert
labels; 0 cornea IDs. Nuclei segment well at 40X and 63X; cell borders and junctions are not visible.

## 4-7. Provisional grades and features
- File: `reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv` (81 rows, all requested columns; hashes traceable).
- Visual review: `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/index.html` (overlays, measurements, grade, confidence, reason),
  `grade_<GRADE>.jpg` contact sheets, `overlays/<image_id>.jpg`, `features.json`.

| Condition (context) | CONTROL | MILD | MODERATE | SEVERE | INSUFFICIENT |
|---|---|---|---|---|---|
| Control (reference, leave-one-out) | 11 | 0 | 0 | 0 | 0 |
| H1 (undocumented) | 14 | 3 | 0 | 0 | 0 |
| Hypo | 7 | 0 | 0 | 0 | 1 |
| Hypo+Met | 14 | 0 | 0 | 0 | 2 |
| Met | 26 | 2 | 0 | 0 | 1 |
| **Total** | **72** | **5** | **0** | **0** | **4** |

- INSUFFICIENT (4): the non-standard exports `Nuc_H7_63X_9.jpg` (RGB 2082×1410), two `Nuc_H7_MET7_63X_1.png` crops, and the
  `2.5 medformin_7D_63X_3.czi nuclei- C=3.tif`.
- MILD (5, confidence 0.42 each): `Nuc_H1_10X_1` (gap fraction; probably the tissue edge at 10X, flag for review),
  `Nuc_H1_40X_2`, `Nuc_H1_40X_3` (nuclear area CV; dense, blurry fields), `Nuc_MET7_63X_3`, `Nuc_MET7_63X_11`.
- Calibrated density (H1): about 3,300-5,500 nuclei/mm² in well-sampled fields.
- Known confound: the reference is all 40X from one session; treated groups are mostly 63X.

## 8. Model comparison
**Not run, deliberately.** The only labels are the rule's own provisional grades: 72 / 5 / 0 / 0. Grouped CV needs ≥ 2
independent groups per class, so a 4-class model is not trainable. A 2-class (CONTROL vs MILD) model would be circular:
it would learn to reproduce our rule, and its score would not be accuracy. The existing grouped-CV machinery
(`scripts/nucleus_benchmark.py`, fine-tuning, ordinal heads, HPC stages) runs the real comparison the moment expert grades
pass the import gate. Validation of the grader so far: unit tests on synthetic lattices (simulated cell loss raises the
grade) and visual checks of segmentation overlays at 40X, 63X and high-zoom 63X.

## 9. HPC
The grader takes seconds per image on a CPU, so no HPC job was needed. Today's SIT run (condition pilot, jobs 3889, 3893,
3897, 3898_0-3, 3902) is documented in `reports/NUCLEUS_HPC_DEMO_RESULTS_2026-11-06.md`. It remains the condition pilot
and is never a severity result. The severity HPC track (stages 01-09 with `task: severity`) is ready for expert labels.

## 10. API and frontend
- `POST /api/nucleus/severity/provisional` (operator): returns `task: corneal_endothelial_severity`, `prediction`
  ∈ {CONTROL, MILD, MODERATE, SEVERE, INSUFFICIENT_EVIDENCE}, rule-derived `class_probabilities` (labelled as not
  calibrated), `confidence`, `measured_features`, `robust_z`, `grading_rationale`, `evidence_status` (PROVISIONAL /
  INSUFFICIENT_EVIDENCE), `rubric_version`, and an overlay image. Optional `pixel_size_um` (from metadata only) enables
  calibrated density.
- `POST /api/nucleus/severity/predict` (expert-validated severity) still returns **409** until a validated bundle exists.
  Condition-pilot labels can never appear in either severity response (tested).
- Frontend: Nucleus → **8 · Severity (provisional)** (upload, grade, overlay, measurements, CSV/JSON export).
  Tab 7 is renamed **Condition pilot**. Verified in a throwaway instance with a local test account.
- Tests: `tests/test_nucleus_severity_rules.py` (5), `webapp/backend/tests/test_nucleus_provisional_severity.py` (3).

## 11. What Mam must validate
Workbook: `datasets/Nucleus/annotations/nucleus_expert_annotation_sheet.xlsx` (sheets: Instructions, Annotations,
**Grading criteria**, **Automated candidates**, which she should open only after grading, Questions, Specimens).
1. Her independent grade for each of the 81 images (+ annotator, date, image quality, reason if she disagrees with the candidate).
2. Whether nuclear signs are an acceptable basis for severity, or whether the grade must come from PAMR/ZO-1. In that case,
   provide the junction channels of the same fields.
3. Cornea IDs, per-specimen vs per-image grading, approved magnification, the H1 condition.
4. CZI originals for the 7-day series (pixel size).

## 12. Reproduce
```powershell
cd E:\cornea
.\.venv_app\Scripts\python.exe scripts\nucleus_czi_metadata.py
.\.venv_app\Scripts\python.exe scripts\nucleus_provisional_grading.py
.\.venv_app\Scripts\python.exe scripts\nucleus_annotation_pack.py
.\.venv_app\Scripts\python.exe -m pytest -q tests
cd webapp\backend; ..\..\.venv_app\Scripts\python.exe -m pytest -q; cd ..\frontend; npm run typecheck; npm run build
# after Mam returns the workbook:
.\.venv_app\Scripts\python.exe scripts\nucleus_import_annotations.py <returned.xlsx> --dry-run
```
After a successful import, the agreement between the rule and the expert (QWK, confusion matrix) is the first real severity
evaluation. The supervised comparison then runs via `hpc/nucleus/NUCLEUS_HPC_TOMORROW_RUNBOOK.md` with `task: severity`.
