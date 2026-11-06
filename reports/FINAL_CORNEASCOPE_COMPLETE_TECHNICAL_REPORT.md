# CorneaScope — Nucleus-based corneal endothelial severity assessment: complete technical report

Repository `Alyssa-286/Cornea`, branch `feature/nucleus-severity-readiness`, HEAD `c355d48` (2026-11-06), in sync with
`origin`. Prepared 2026-11-06 from an audit of the code, data, outputs, a fresh test run and the running application.
Companion documents (same folder): implementation audit, research background, dataset profile, algorithm explanation,
feature engineering, algorithm comparison, results, website verification, limitations, completed/pending work.
Visual evidence: `reports/FINAL_VISUALS/` (index: `FINAL_VISUALS/README.md`).

---

## 1. Executive summary

- **Goal.** Grade corneal endothelial damage from microscopy images as CONTROL · MILD · MODERATE · SEVERE.
- **Built.** A complete, reproducible pipeline: DAPI nuclear segmentation → seven scale-free nuclear indicators → robust
  comparison with untreated controls → point-based **provisional** grade with confidence, rationale and evidence status →
  served by CorneaScope (FastAPI + React) in a "Severity (provisional)" tab.
- **Result on 81 unique images:** CONTROL 72 · MILD 5 (all low confidence 0.42) · MODERATE 0 · SEVERE 0 ·
  INSUFFICIENT_EVIDENCE 4. Re-run today: identical.
- **Not validated.** No expert has graded any image (0/81), so **no severity accuracy exists**. Cut-offs are
  project-specific.
- **Separate experiment.** An experimental-condition pilot (Control/Hypo/Hypo+Met/Met) reached grouped-CV macro-F1
  0.676 ± 0.216 (DINOv2 + handcrafted, logistic regression). It is **not** a severity result.
- **Key finding.** The DAPI-only exports carry almost no nuclear damage signal relative to the untreated reference; the
  lab's damage readout (PAMR/ZO-1 junctions) is in channels these files do not contain.
- **Next action.** Mam grades the 81 images in the annotation workbook (and states whether nuclear signs are an
  acceptable basis), plus cornea IDs.
- **Tests.** Research 89 passed, backend 90 passed, frontend typecheck + build clean.

## 2. Research motivation
Endothelial cells keep the cornea clear and barely regenerate (Joyce 2003). Storage and treatment stress (hypothermia,
metformin) may injure them. A consistent, explainable four-level grade would let the lab compare conditions and
interventions objectively and at scale.

## 3. Problem definition
Given one DAPI image of ex-vivo corneal endothelium, output a grade in {CONTROL, MILD, MODERATE, SEVERE} or
INSUFFICIENT_EVIDENCE, with the measurements and reasons behind it, without claiming more than the image supports.
Four related tasks must be kept apart (details: research background §3): condition classification (exists, pilot),
morphological damage assessment (exists, provisional), clinical grading (information only), expert-validated severity
classification (blocked).

## 4. Scientific background
Damage shows as cell loss, enlargement, polymegathism, pleomorphism, junction disruption, nuclear condensation and
fragmentation, and bare areas. ZO-1 and phalloidin reveal borders and junctions; DAPI shows nuclei only. DAPI can give
count/density (if calibrated), spacing, gaps, nuclear size variability, irregularity, condensation and fragments. It
cannot give cell area, hexagonality, junction integrity or viability. → `FINAL_RESEARCH_BACKGROUND_AND_LITERATURE.md`.

## 5. Literature review
Published: JCS ECD bands (Kinoshita 2014: ≥ 2000 / 1000–2000 / 500–1000 / < 500 cells/mm²); CEE-System grades I–V from
density + Xin-Value (Li 2025, needs cell borders); Hoechst-based nuclear ECD (Ninotta 2026); apoptotic condensation and
fragmentation (Cho 1999); hypothermic damage is junctional in this lab's model (Thanuja 2021); the lab's PAMR/ZO-1
four-grade scheme (Shilpashree 2023). **No publication gives nuclear-indicator thresholds for Mild/Moderate/Severe**, so
ours are project-specific. Full table with DOIs: research background §4.

## 6. Dataset description
89 primary files → **81 unique** (8 byte-identical copies removed; 17 exact-duplicate groups; 21 near-duplicate groups).
Conditions: Control 11, Hypo 8, Hypo+Met 16, Met 29, H1 (undocumented) 17. Magnification: 63X 46, 40X 32, 10X 1, 20X 1,
unknown 1. 77 are 1024 × 1024 RGB JPEG; 4 non-standard. Pixel size known for H1 only (17). 0 expert labels, 0 cornea IDs.

![By magnification](FINAL_VISUALS/charts/dataset_by_magnification.png)
![By condition](FINAL_VISUALS/charts/dataset_by_condition.png)

## 7. Dataset quality audit
DAPI-only (R/G p99 ≤ 26, B 75–253). Controls are all 40X from one acquisition group; treated images mostly 63X →
**acquisition confound**. Visual issues: out-of-focus regions, dense blurry H1 40X fields, coarse-chromatin 63X nuclei,
tissue edges at 10X. → `FINAL_NUCLEUS_DATASET_PROFILE.md`.

![Eligibility](FINAL_VISUALS/charts/dataset_eligibility.png)

## 8. Preprocessing
Blue channel / 255 → Gaussian background (σ = 50) subtracted, clipped at 0 → square-root intensity compression.
Rotation/augmentation exists only for the condition-pilot training folds, not for grading.

## 9. Segmentation
Two-pass, scale-adaptive: pass 1 (σ = 3, closing r = 3, Otsu) estimates the typical nuclear area (area-weighted median,
capped by distance-transform peaks) → diameter d; pass 2 smooths with σ = max(1.5, d/12), Otsu, closes with
r = max(1, round(d/10)), fills holes, opens; small objects (< 0.25 A) are counted as fragments and removed; nuclei are split by
marker watershed on the smoothed distance transform (peaks ≥ 0.6 d apart, height ≥ 0.12 d).

![Segmentation workflow](FINAL_VISUALS/algorithm/segmentation_workflow.png)
![Steps on a control image](FINAL_VISUALS/segmentation/steps_Nuc_c_40x_1.png)

*Real intermediate arrays for `Nucleus/Control/40x/Nuc_c_40x_1.jpg` (d = 45.7 px, 117 nuclei). The dim right half shows
the missed-dim-nuclei failure mode.* Further examples: `steps_Nuc_MET7_63X_11.png`, `steps_Nuc_H1_63X_1.png`.

## 10. Feature engineering
Graded (scale-free): spacing index, spacing CV, gap fraction, nuclear area CV, irregular fraction (solidity < 0.85),
condensed fraction (< 0.5 × median area and > 1.5 × median intensity), fragment ratio. Reported only: focus, saturation,
foreground fraction, calibrated density, nuclear area in µm², JCS band. → `FINAL_FEATURE_ENGINEERING_ANALYSIS.md`.

![Feature workflow](FINAL_VISUALS/algorithm/feature_extraction_workflow.png)

## 11. Provisional grading algorithm
Reference = 11 untreated Controls (leave-one-out for Controls). Robust z per indicator; z > 2 → 1 point, z > 4 → 2 points;
sum 0–1 CONTROL, 2–4 MILD, 5–7 MODERATE, ≥ 8 SEVERE. Insufficient evidence for non-standard exports, < 15 nuclei,
median nuclear area < 40 px, unreadable files. → `FINAL_SEVERITY_ALGORITHM_EXPLANATION.md`.

## 12. Mathematical formulation

$$s_k=\max\!\big(1.4826\,\mathrm{median}|v-\mu_k|,\ \max(0.1|\mu_k|, m_k)\big),\quad z_k=\frac{x_k-\mu_k}{s_k},\quad
P=\sum_k \big[\mathbb 1(z_k>2)+\mathbb 1(z_k>4)\big]$$

$m$ = 0.01 (gap), 0.02 (condensed, fragments), 0.001 otherwise. Confidence $c=\min(0.9,\,0.35+0.15\min_b|P-b|)$,
$b\in\{1.5,4.5,7.5\}$, capped 0.45 if N < 30, 0.30 if insufficient. Likelihoods: softmax of $-(P-c_g)^2/4.5$ with
$c=(0,3,6,9.5)$ — not calibrated.

Worked example `Nuc_MET7_63X_11.jpg`: area CV 0.591 (z +2.21, +1), fragment ratio 0.304 (z +2.71, +1), others ≤ 0.14 →
P = 2 → **MILD**, confidence 0.42, likelihoods 0.331 / 0.645 / 0.023 / 0.000. Its overlay shows split kidney-shaped
nuclei, so the grade may be a segmentation artefact.

![Grading workflow](FINAL_VISUALS/algorithm/reference_and_grading_workflow.png)
![Decision flowchart](FINAL_VISUALS/algorithm/severity_decision_flowchart.png)

## 13. Architecture

![Current architecture](FINAL_VISUALS/architecture/current_system_architecture.png)

*Current implemented system. Green = implemented and tested; amber dashed = implemented, partially tested (rule engine
cut-offs, result display, importer); grey dashed = FUTURE (expert grades, group-aware training, validated model,
agreement study). Mermaid source: `architecture/current_system_architecture.mmd`.*

![Future architecture](FINAL_VISUALS/architecture/future_validated_architecture.png)

*FUTURE / NOT YET IMPLEMENTED target architecture.*

## 14. End-to-end workflow
Batch: `scripts/nucleus_provisional_grading.py` reads the manifest (81 representatives) and CZI pixel sizes → `assess()`
each image → builds the Control reference → `grade()` → writes CSV, overlays, contact sheets, `features.json`, `index.html`.
Web: upload → `/api/nucleus/severity/provisional` → `NucleusService.provisional_severity()` (isolated module + stored
reference) → JSON + overlay → results card.

![Browser workflow](FINAL_VISUALS/architecture/browser_workflow.png)

## 15. Algorithm comparisons
Severity: rule-based grading selected; supervised models (classical, frozen deep, fine-tuned CNN, ordinal) are
implemented but **not run** for severity because there are no labels and two classes have no examples; training on the
rule's output was rejected as circular. Condition pilot (appendix): 54 candidates under grouped CV; DINOv2+handcrafted
LogReg 0.676 ± 0.216 selected over linear SVM 0.683 ± 0.190 by the pre-registered tie rule; fine-tuned CNNs 0.28–0.48;
baselines 0.16–0.22. → `FINAL_ALGORITHM_AND_MODEL_COMPARISON.md`.

## 16. Results

| Grade | Images |
|---|---:|
| CONTROL | 72 |
| MILD | 5 |
| MODERATE | 0 |
| SEVERE | 0 |
| INSUFFICIENT_EVIDENCE | 4 |

![Grade distribution](FINAL_VISUALS/charts/grade_distribution.png)
![Grade by condition](FINAL_VISUALS/charts/grade_by_condition.png)
![Confidence](FINAL_VISUALS/charts/confidence_distribution.png)

Per condition, magnification, confidence, MILD/INSUFFICIENT lists, reference table: `FINAL_RESULTS_AND_PERFORMANCE_ANALYSIS.md`.
Calibrated density (H1, ≥ 80-nucleus fields): 3,303–5,490 nuclei/mm².

## 17. Result interpretation
- Almost no nuclear damage signal relative to the untreated reference. Treated groups appear *less* disordered, which is
  most plausibly the 40X-vs-63X / session difference, **not** a treatment benefit.
- The 5 MILD candidates have plausible technical explanations (tissue edge, blur, split nuclei) and need expert review.
- No MODERATE/SEVERE exists in this data; none was fabricated.

## 18. Website implementation
FastAPI backend + React/TypeScript/Vite frontend; Nucleus page with 11 tabs; tab 8 "Severity (provisional)" uploads
images, shows overlay, grade, evidence status, confidence, likelihood bars (marked not calibrated), rationale,
features with z, CSV/JSON export. Tab 7 "Condition pilot" is separate. → `FINAL_WEBSITE_IMPLEMENTATION_AND_VERIFICATION.md`.

![Severity tab](FINAL_VISUALS/screenshots/02_severity_tab_before_upload.png)

## 19. API design
`POST /api/nucleus/severity/provisional` (operator; multipart `files`; optional `pixel_size_um` 0.01–10) → task,
evidence_status, validated=false, notice, classes, rubric_version, reference_n, predictions[ {prediction,
candidate_grade, class_probabilities, probability_note, confidence, measured_features, robust_z, grading_rationale,
evidence_status, rubric_version, overlay, sha256} ]. `POST /api/nucleus/severity/predict` → 409 until a validated
`task_id=severity` bundle exists. Condition labels can never appear in severity responses.

## 20. Test results (verification matrix)

| Test | Command | Count | Result | Proves | Does not prove |
|---|---|---|---|---|---|
| Research suite | `.\.venv_app\Scripts\python.exe -m pytest -q tests` | 89 | **89 passed** (79 s) | data/manifest logic, pipeline, importer, grader behaviour on synthetic images | segmentation accuracy on real nuclei; clinical validity |
| ↳ `test_nucleus_severity_rules.py` | | 5 | passed | disc counting; density only with pixel size; simulated cell loss raises grade; blank → insufficient; no condition labels | that cut-offs match an expert |
| ↳ `test_nucleus_annotation_import.py` | | 7 | passed | workbook validation and import incl. synthetic end-to-end severity path | that Mam's real file will import (not yet returned) |
| ↳ `test_nucleus.py`, `test_nucleus_pipeline.py` | | 28 + 35 | passed | audit, augmentation, folds, leakage, export | — |
| Backend suite | `cd webapp\backend; ..\..\.venv_app\Scripts\python.exe -m pytest -q` | 90 | **90 passed** (181 s) | API auth/CSRF, routing, storage, alerts | browser rendering |
| ↳ `test_nucleus_provisional_severity.py` | | 3 | passed | response schema and vocabulary; files required; validated route stays 409; operator role required | grade correctness |
| ↳ `test_nucleus_severity_routing.py` | | 3 | passed | a severity bundle enables the route; wrong class order / condition bundle keeps it gated | — |
| Frontend | `npm run typecheck`; `npm run build` | — | clean; 613 modules built | type safety, build | runtime behaviour |
| Grader reproducibility | in-memory re-run vs CSV | 81 | 0 mismatches | determinism | correctness |
| Browser integration | `python scripts\final_visuals_screenshots.py` (throwaway :8001) | 4 uploads + 1 API call | CONTROL, MILD, INSUFFICIENT rendered; batch of 3; `/severity/predict` 409 | real file-input → API → UI path | OS file dialog itself; other browsers |
| Export integrity | `sha256sum exports/nucleus_final_export.zip` | 1 | matches stored hash | condition bundle unchanged | — |

Logs: `reports/FINAL_VISUALS/test_logs/`.

## 21. Visual evidence
Index with captions, types and sources: `reports/FINAL_VISUALS/README.md` (architecture, algorithm, segmentation,
grading examples, charts, screenshots, roadmap).

![Grading examples](FINAL_VISUALS/grading/example_control_Nuc_c_40x_1.png)
![Insufficient](FINAL_VISUALS/grading/example_insufficient_evidence_Nuc_H7_MET7_63X_1.png)

## 22. Limitations
DAPI-only; no borders, no ZO-1/PAMR; no expert labels; no MODERATE/SEVERE; no cornea IDs; acquisition confound;
calibration for 17/81; segmentation split/merge/miss errors; project-specific cut-offs; heuristic confidence.
→ `FINAL_LIMITATIONS_AND_FAILURE_ANALYSIS.md`.

## 23. Completed work
See `FINAL_COMPLETED_AND_PENDING_WORK.md` §A: audit, segmentation, features, provisional grades, review pack, API, UI,
annotation workbook/importer, condition pilot on HPC, tests, documentation.

## 24. Outstanding work
§B–C of the same file. P0: Mam's grades, decision on grading basis, cornea IDs.

## 25. Future roadmap

![Roadmap](FINAL_VISUALS/roadmap/development_roadmap.png)

| Phase | Milestones / deliverables | Depends on | Tests / acceptance criteria |
|---|---|---|---|
| 1 Current provisional system | grader, CSV, review pack, API, UI (**done**) | — | tests green; reproducible CSV |
| 2 Mam's expert validation | 81 graded images; basis decision; disagreements recorded; second grader if possible | workbook | importer dry-run passes; QWK(rule, Mam) and confusion matrix reported; inter-rater κ |
| 3 Additional channels | PAMR / ZO-1 for the same fields; CZI pixel sizes | lab | channels registered to DAPI; border segmentation checked visually; cell area, CV, hexagonality computed |
| 4 Validated four-class dataset | specimen-level, leakage-safe manifest with all four grades | 2, 3, cornea IDs | ≥ 2 independent corneas per class (more for a credible estimate); validator reports 0 leaks |
| 5 Model comparison | rule vs classical vs frozen deep vs CNN vs ordinal, grouped CV by cornea (HPC stages 01–09, `task: severity`) | 4 | pre-registered metric (QWK / macro-F1), bootstrap CIs, beats rule baseline |
| 6 Independent evaluation | held-out corneas never used in selection | 5 | test-set QWK with CI; per-class recall; calibration (ECE) |
| 7 Production CorneaScope | `task_id=severity` bundle on `/severity/predict`; calibrated confidence; provenance and versioning | 6 | route returns predictions only from a validated bundle; monitoring; documented model card |

## 26. Reproducibility commands (PowerShell, from `E:\cornea`)

```powershell
# 1 environment (existing venv)
.\.venv_app\Scripts\Activate.ps1
# 2-3 provisional grading → CSV, overlays, review HTML, features.json (overwrites those outputs)
.\.venv_app\Scripts\python.exe scripts\nucleus_czi_metadata.py
.\.venv_app\Scripts\python.exe scripts\nucleus_provisional_grading.py
# 4 open the visual review
start reports\NUCLEUS_SEVERITY_VISUAL_REVIEW\index.html
# 5-6 backend serving the built frontend (port 8000)
cd webapp\frontend; npm run build; cd ..\..
.\.venv_app\Scripts\python.exe -m uvicorn corneascope_server.main:create_app --factory --app-dir webapp\backend --host 127.0.0.1 --port 8000
# (frontend dev server alternative: cd webapp\frontend; npm run dev)
# 7 research tests
.\.venv_app\Scripts\python.exe -m pytest -q tests
# 8 backend tests
cd webapp\backend; ..\..\.venv_app\Scripts\python.exe -m pytest -q; cd ..\..
# 9 frontend typecheck and build
cd webapp\frontend; npm run typecheck; npm run build; cd ..\..
# 10 upload test: browser → Nucleus Analysis → 8 · Severity (provisional) → Upload DAPI image(s) → Grade
#    scripted (throwaway instance on 8001 must be running): python scripts\final_visuals_screenshots.py
# 11 documentation visuals
.\.venv_app\Scripts\python.exe scripts\final_visuals_data.py
.\.venv_app\Scripts\python.exe scripts\final_visuals_diagrams.py
# after Mam returns the workbook
.\.venv_app\Scripts\python.exe scripts\nucleus_import_annotations.py <returned.xlsx> --dry-run
```

## 27. References
Kinoshita S et al., Nippon Ganka Gakkai Zasshi 2014, PMID 24640787 · Li D et al., npj Digit Med 2025,
doi:10.1038/s41746-025-02239-0 · Shimazaki J et al., Br J Ophthalmol 1996;80:69, doi:10.1136/bjo.80.1.69 · Sierra JS et
al., Biomed Opt Express 2023, doi:10.1364/BOE.477495 · McMullen AJ et al., Transl Vis Sci Technol 2024,
doi:10.1167/tvst.13.11.27 · Ninotta S et al., Sci Rep 2026, doi:10.1038/s41598-026-35103-6 · Sagnial T et al., Sci Rep
2025, doi:10.1038/s41598-025-91512-z · Cho KS et al., IOVS 1999, PMID 10102288 · Thanuja MY et al., J Ocul Pharmacol Ther
2021, doi:10.1089/jop.2021.0036 · Shilpashree PS et al., J Ocul Pharmacol Ther 2023, doi:10.1089/jop.2022.0154 · Benetz BAM
et al., TVST 2024, doi:10.1167/tvst.13.8.40 · Rouhbakhshzaeri M et al., JCRS 2019, PMID 30527441 · Lee BJ et al., IOVS 2026,
PMID 41789845 · Joyce NC, Prog Retin Eye Res 2003 · Oquab M et al. (DINOv2) · Cao W et al. (CORAL) · Shi X et al. (CORN) ·
Tejani AS et al. (CLAIM 2024), doi:10.1148/ryai.240300 · full verified list: `reports/nucleus_literature_references.csv`.

## 28. Appendices
- A. Condition pilot (not severity): `FINAL_ALGORITHM_AND_MODEL_COMPARISON.md` Appendix A;
  `NUCLEUS_HPC_DEMO_RESULTS_2026-11-06.md`.
- B. Grading protocol: `docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md`.
- C. Earlier reports: `NUCLEUS_SEVERITY_MASTER_HANDOFF_2026-11-06.md`, `NUCLEUS_SEVERITY_DATASET_ASSESSMENT.md`,
  `NUCLEUS_MODEL_SELECTION_DEFENSE.md`, `NUCLEUS_EXPERIMENT_PROTOCOL.md`.
- D. Implementation audit and git state: `FINAL_CORNEASCOPE_IMPLEMENTATION_AUDIT.md`.
