# CorneaScope: implementation audit (Nucleus severity track)

Audit date: 2026-11-06 (afternoon, after this morning's pushes). Branch `feature/nucleus-severity-readiness`.
Everything below was checked against the repository, output files, a fresh test run and the running application.
Nothing is labelled complete only because a file exists.

## 1. Git state

| Item | Value |
|---|---|
| HEAD | `c355d48` (2026-11-06 10:16 IST), "Nucleus: provisional four-class severity grader, review pack, API and UI" |
| Remote | `origin/feature/nucleus-severity-readiness` = `c355d48`. 0 commits ahead, 0 behind (after `git fetch --all`) |
| `main` | `fcb3b3f` (Adarsh, 2026-11-05: Nucleus module) |
| Uncommitted | `src/cornea_ml/nucleus/severity_rules.py`: adds an optional `debug` dict to `segment()` that receives intermediate arrays for the documentation figures. The grade is identical with or without it (re-run below: 81/81 match). |
| Untracked | `reports/FINAL_VISUALS/`, `reports/FINAL_*.md/.pptx/.pdf` (this documentation), `scripts/final_visuals_*.py`, `runs/local_inference_check.csv`, `runs/nucleus_oof_gallery.html`, `runs/preflight/`, `.claude/` |

### This morning's pushes (2026-11-06)

| Commit | Time (IST) | What it did |
|---|---|---|
| `0f39aff` | 09:00 | HPC preflight gates on a CUDA matmul instead of `nvidia-smi` (NVML driver/library mismatch on `sit-gpu`) |
| `c2c2b19` | 09:04 | Task-aware export version; SIT facts recorded in runbook |
| `0d440c6` | 09:25 | HPC run results: **condition pilot** (Control/Hypo/Hypo+Met/Met) trained on SIT (2× L40). Bundle `nucleus-condition-pilot-2.0.0-hpc` installed in `exports/nucleus_final_export/` |
| `c355d48` | 10:16 | **Provisional four-class severity grader** (rules, batch script, CSV, visual review, API `POST /api/nucleus/severity/provisional`, frontend tab 8, annotation workbook update, protocol, literature review, handoff) |

Earlier: `86d2658` (2026-11-05 23:46) severity-readiness pipeline, annotation pack, HPC runbook; `fcb3b3f` (Adarsh) the Nucleus module.

## 2. Verification performed for this audit

| Check | Command / method | Result |
|---|---|---|
| Research tests | `.venv_app\Scripts\python.exe -m pytest -q tests` | **89 passed**, 0 failed, 3 warnings (79 s). Log: `reports/FINAL_VISUALS/test_logs/research_pytest.txt` |
| Backend tests | `cd webapp\backend; ..\..\.venv_app\Scripts\python.exe -m pytest -q` | **90 passed**, 0 failed, 2 warnings (181 s). Log: `.../backend_pytest.txt` |
| Frontend | `npm run typecheck; npm run build` | tsc clean; Vite build OK (613 modules). Log: `.../frontend_typecheck_build.txt` |
| Grader reproducibility | Re-ran `assess → build_reference (LOO) → grade` in memory for all 81 images, no files written | **0 mismatches** in grade and nuclei count against the committed CSV |
| CSV counts | parsed `reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv` | CONTROL 72, MILD 5, MODERATE 0, SEVERE 0, INSUFFICIENT_EVIDENCE 4 (= 81) |
| Condition-pilot numbers | `exports/nucleus_final_export/evaluation/model_comparison_all.csv` | LogReg 0.6765 ± 0.2165 (selected), linear SVM 0.6833 ± 0.1902: match the HPC report |
| Export integrity | `sha256sum exports/nucleus_final_export.zip` | `552b463a…1d7e`, equal to the stored `.sha256`; `git status exports datasets` clean |
| Website | Throwaway instance (port 8001, separate data dir, generated test account); real dataset files uploaded through the page's `<input type=file>` (Playwright) | CONTROL, MILD and INSUFFICIENT_EVIDENCE all returned and rendered; validated route returns 409. See `FINAL_WEBSITE_IMPLEMENTATION_AND_VERIFICATION.md` |
| DAPI-only claim | 99th percentile per channel over the 77 standard exports | R p99 ≤ 26, G p99 ≤ 25, B p99 75–253: signal only in blue |

## 3. Implementation inventory

Status legend: **CT** = complete and tested · **IT** = implemented, not fully tested · **PI** = partially implemented ·
**NI** = not implemented · **BL** = blocked by data or expert annotations.

| Component | Purpose | Files | Algorithm / technology | Status | Evidence |
|---|---|---|---|---|---|
| Dataset audit + manifests | Hashes, duplicates, magnification, quality, leakage groups | `scripts/nucleus_audit.py`, `nucleus_manifests.py`, `datasets/Nucleus/manifests/*.csv` | SHA-256, perceptual hash, Laplacian variance | CT | `tests/test_nucleus.py` (28), manifests present |
| CZI metadata extraction | Pixel size, session time | `scripts/nucleus_czi_metadata.py`, `nucleus_czi_metadata.csv` | CZI XML parsing | CT (H1 only: 17/81 have CZI) | manifest rows with `pixel_size_um_x` |
| Augmentation | Rotation/flip, fold-safe | `scripts/nucleus_augment.py`, `nucleus_fold_augmentation_index.csv` | dihedral / standard8 | CT | `test_nucleus_pipeline.py` |
| DAPI extraction + preprocessing | Nuclear plane | `severity_rules.dapi_plane`, `segment` | blue channel /255; Gaussian σ=50 background subtraction; √ intensity | CT | unit tests + 81/81 reproduction |
| Nuclear segmentation | Nucleus instances | `severity_rules.segment` | Otsu, binary closing/fill/opening, distance transform, `peak_local_max`, marker watershed (scikit-image, SciPy) | IT (synthetic tests + visual checks; no manual nucleus ground truth) | `test_segmentation_counts_discs`; overlays for 81 images |
| Segmentation QC | Evidence gate | `severity_rules.assess` | ≥15 nuclei, median area ≥40 px, standard export, focus score | CT | `test_blank_image_is_insufficient`; 4 INSUFFICIENT images |
| Feature extraction | 7 scale-free indicators + density | `severity_rules.measure` | regionprops, k-d tree NN, convex hull | CT (computation); indicators not biologically validated | `test_calibrated_density_only_with_pixel_size` |
| Reference statistics | Control distribution | `severity_rules.build_reference` | median, 1.4826·MAD, spread floor, leave-one-out | CT | `features.json` reference_stats |
| Provisional grading engine | Points → grade | `severity_rules.grade` | robust z, 1/2 points, cut-offs 2/5/8 | IT: code tested; cut-offs project-specific and **not expert-validated** | `test_cell_loss_raises_grade`, `test_grade_vocabulary_never_condition_labels` |
| Batch grading + review pack | CSV, overlays, sheets, HTML | `scripts/nucleus_provisional_grading.py`, `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/` | — | CT | reproduction 0 mismatches |
| Backend provisional API | Serve grades | `webapp/backend/corneascope_server/nucleus.py::provisional_severity`, `main.py` route | FastAPI, multipart upload, isolated module load | CT | `test_nucleus_provisional_severity.py` (3) + live browser run |
| Validated severity API | Expert-validated model | `POST /api/nucleus/severity/predict` | requires bundle with `task_id=severity` | **BL** (returns 409) | `test_nucleus_severity_routing.py`; live 409 |
| Frontend Nucleus page | 11 tabs | `webapp/frontend/src/pages/Nucleus.tsx` | React 19 + TypeScript + Vite | CT (typecheck/build) + screenshots | `reports/FINAL_VISUALS/screenshots/` |
| Severity (provisional) tab | Upload, grade, overlay, features, CSV/JSON | `Nucleus.tsx::ProvisionalSeverity`, `api.ts::nucSeverityProvisional` | — | IT: real upload path exercised by Playwright; no automated frontend test | screenshots 02–06 |
| Condition pilot (separate task) | Control/Hypo/Hypo+Met/Met | `scripts/nucleus_benchmark.py`, `nucleus_finetune.py`, `nucleus_compare.py`, `exports/nucleus_final_export/` | DINOv2-small + handcrafted, LogReg | CT as a **condition** pilot (grouped CV); not severity | `reports/NUCLEUS_HPC_DEMO_RESULTS_2026-11-06.md` |
| HPC package | Slurm stages 00–10 | `hpc/nucleus/`, `scripts/hpc_preflight.sh` | Slurm, checksummed bundles | CT for condition task; severity track BL | jobs 3889–3902 |
| Expert annotation workbook | Mam's grades | `datasets/Nucleus/annotations/nucleus_expert_annotation_sheet.xlsx`, `scripts/nucleus_annotation_pack.py` | openpyxl | CT (built); **0/81 returned** | file present |
| Annotation importer | Validate + import grades | `scripts/nucleus_import_annotations.py` | schema checks, dry-run | CT on synthetic labels; BL on real data | `test_nucleus_annotation_import.py` (7) |
| Rule-vs-expert agreement (QWK, confusion) | First real severity evaluation | — | — | **NI / BL** | needs expert grades |
| Supervised 4-class severity model | Trained classifier | stages 01–09 with `task: severity` | grouped CV, ordinal heads (CORAL/CORN) ready | **BL** (0 labels; 0 MODERATE/SEVERE) | stage 01 exits 2 with severity task |
| Junction (ZO-1 / PAMR) features for the same fields | Cell borders, hexagonality | — | — | **NI** (channel not in exports) | channel measurement above |

## 4. Bottom line
- The **provisional** four-class grader works end to end (research script → CSV/overlays → API → browser) and is reproducible.
- No severity **accuracy** exists or can exist yet: there are no expert grades.
- The only trained model is the **condition pilot**, which predicts experimental groups, not severity.
