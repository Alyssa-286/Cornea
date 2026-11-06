# CorneaScope website: implementation and verification

## 1. Stack

| Layer | Technology | Location |
|---|---|---|
| Frontend | React 19 + TypeScript 5.9 + Vite 8, React Router 7, Recharts | `webapp/frontend/src/` (`pages/Nucleus.tsx`, `api.ts`, `types.ts`) |
| Backend | FastAPI (Uvicorn), SQLite (audit log, history), session cookie + `X-CS-Request` CSRF header, roles viewer/operator | `webapp/backend/corneascope_server/` (`main.py` routes, `nucleus.py` service) |
| Serving | FastAPI serves the built PWA from `webapp/frontend/dist` at `/` and the API under `/api` | `main.py` L742+ |
| Research code | `src/cornea_ml/nucleus/severity_rules.py`, loaded **by file path as an isolated module** (`corneascope_nucleus_severity_rules`), so it can never shadow a model bundle's own code | `nucleus.py::_severity_rules` L417–436 |

![Frontend/backend](FINAL_VISUALS/architecture/frontend_backend_communication.png)

*Figure 1. Frontend/backend communication (architecture diagram, current).*

![Browser workflow](FINAL_VISUALS/architecture/browser_workflow.png)

*Figure 2. Browser workflow: select file → upload → validation → grading service → features → rule grade → response → results panel.*

## 2. Nucleus page

`Nucleus Analysis` has 11 tabs: 1 Overview · 2 Gallery · 3 Audit · 4 Augmentation · 5 Preprocessing · 6 Models ·
**7 Condition pilot** (experimental groups, separate) · **8 Severity (provisional)** · 9 Annotation · 10 Report ·
11 Readiness.

## 3. API

### `POST /api/nucleus/severity/provisional` (operator role)
Request: `multipart/form-data`, one or more `files` (jpg/jpeg/png/tif/tiff/bmp, ≤ `max_upload_mb`, ≤ `max_batch_images`);
optional query `pixel_size_um` (0.01–10, from acquisition metadata only). Header `X-CS-Request: 1`, session cookie.

Response (actual, `Nuc_MET7_63X_11.jpg`, captured from the live run; overlay truncated):
```json
{
  "task": "corneal_endothelial_severity", "evidence_status": "PROVISIONAL", "validated": false,
  "notice": "Research-derived PROVISIONAL grading from DAPI nuclear measurements. Not expert-validated, ...",
  "classes": ["CONTROL", "MILD", "MODERATE", "SEVERE"], "rubric_version": "nucleus-provisional-rubric-1.0",
  "reference_n": 11, "images": 1,
  "predictions": [{
    "task": "corneal_endothelial_severity", "filename": "Nuc_MET7_63X_11.jpg",
    "sha256": "1bba975de08e2fd1216adb757a11b91cb9f4f45b31b08029820e4a81efcc5a55",
    "prediction": "MILD", "candidate_grade": "MILD",
    "class_probabilities": {"CONTROL": 0.3314, "MILD": 0.6455, "MODERATE": 0.023, "SEVERE": 0.0},
    "probability_note": "Rule-derived grade likelihoods (smoothed point cut-offs), NOT calibrated probabilities.",
    "confidence": 0.42,
    "measured_features": {"focus_score": 7.1509, "nuclei_count": 23.0, "spacing_index": 1.3289, "spacing_cv": 0.2709,
      "gap_fraction": 0.0, "area_cv": 0.5914, "irregular_fraction": 0.2174, "condensed_fraction": 0.0,
      "fragment_ratio": 0.3043, "...": "..."},
    "robust_z": {"spacing_index": -0.46, "spacing_cv": -0.16, "gap_fraction": 0.0, "area_cv": 2.21, "...": "..."},
    "grading_rationale": "2 damage points against the untreated-control reference (n=11); abnormal: area_cv 0.591 (z +2.2, +1); fragment_ratio 0.304 (z +2.7, +1)",
    "evidence_status": "PROVISIONAL", "rubric_version": "nucleus-provisional-rubric-1.0",
    "overlay": "data:image/jpeg;base64,..."
  }]
}
```
Full captured responses (without overlays): `FINAL_VISUALS/screenshots/screenshot_api_log.json`.

Errors: 422 no files / bad pixel size; 400-class `NucleusError` for unsupported type, oversize, unreadable image or
missing reference (`run scripts/nucleus_provisional_grading.py`); 403 without CSRF header or role; out-of-date reference
(rubric mismatch) is refused.

### `POST /api/nucleus/severity/predict` (expert-validated severity)
Returns **409** "Four-class Nucleus severity prediction is unavailable: no expert-verified severity labels exist and no
validated severity model has been exported." — verified live today. It will only serve a bundle whose manifest declares
`task_id = severity` with the ordered four classes.

### `POST /api/nucleus/predict` (condition pilot)
Serves the installed `nucleus-condition-pilot-2.0.0-hpc` bundle (`task_id: condition`). Its labels are Control / Hypo /
Hypo+Met / Met and can never appear in a severity response.

## 4. How the service works (`NucleusService.provisional_severity`)
1. Validate count, size, extension.
2. Write each upload to a temporary directory; `assess(path, pixel_size_um, standard_export=True)` → segmentation +
   features + QC.
3. `grade(features, reference)` with the stored full reference (n = 11, `features.json`), if features exist.
4. Set `prediction` = INSUFFICIENT_EVIDENCE when QC failed (candidate kept; confidence ≤ 0.3).
5. Render a 384-px JPEG overlay (blue DAPI, yellow nucleus outlines), base64-encode it.
6. Write an audit-log entry (`nucleus.severity_provisional`) with the grade counts.

## 5. Display (`ProvisionalSeverity` component)
- Warning banner: "Provisional research grading — not expert-validated".
- Upload button (`<input type=file multiple accept=image/*,.tif,.tiff>`), optional pixel-size field ("Only from
  acquisition metadata (CZI)… never guessed").
- Per image: overlay, filename, grade pill, evidence-status pill, confidence, candidate grade if different, likelihood
  bars with the "NOT calibrated" note, rationale, feature list with z-scores, CSV/JSON export.
- The original image is not shown separately in this tab; the overlay *is* the original DAPI image with outlines. Originals
  are browsable in tab 2 (Gallery).

## 6. Screenshots (genuine)

All screenshots were taken on **2026-11-06** from the **throwaway instance on port 8001** (`corneascope-throwaway` in
`.claude/launch.json`: separate `CS_DATA_DIR` in a scratch folder, generated local test account `demo_operator`). The
user's own instance (port 8000, real data directory) was **not** used or modified. Capture script:
`scripts/final_visuals_screenshots.py` (Playwright Chromium, 1440 × 900 at 1.5× scale).

**Upload path tested:** the script puts real dataset files into the page's real `<input type="file">` element
(`set_input_files`, the same code path as choosing files in the browser dialog: React `onChange` → `FormData` →
`fetch`). It does not drive the operating-system file dialog itself, which no automation tool here can do. No internal
dataset endpoint was used for grading.

| # | Screenshot | Shows |
|---|---|---|
| 1 | `screenshots/01_nucleus_page_overview.png` | Nucleus page, overview tab (89 / 81 / 60 / 616 / **0 verified severity labels**) |
| 2 | `screenshots/02_severity_tab_before_upload.png` | Severity (provisional) tab, warning banner, upload, pixel-size field |
| 3 | `screenshots/03_control_selected.png` | `Nuc_c_40x_1.jpg` selected ("1 selected") |
| 4 | `screenshots/03_control_result_card.png`, `_result_page.png` | real **CONTROL** result: overlay, confidence 0.57, features |
| 5 | `screenshots/04_mild_result_card.png`, `_result_page.png` | real **MILD** candidate `Nuc_MET7_63X_11.jpg`, confidence 0.42, rationale |
| 6 | `screenshots/05_insufficient_result_card.png` | real **INSUFFICIENT_EVIDENCE** (7-nucleus PNG crop, candidate MILD, confidence 0.30) |
| 7 | `screenshots/06_batch_three_images_result_page.png` | batch of the three files: CONTROL, MILD, INSUFFICIENT_EVIDENCE |
| 8 | `screenshots/07_condition_pilot_tab_separate.png` | tab 7 Condition pilot, separate task |
| — | MODERATE / SEVERE | **not captured: no source image receives these grades**; nothing was fabricated |

![Severity tab](FINAL_VISUALS/screenshots/02_severity_tab_before_upload.png)
![MILD result](FINAL_VISUALS/screenshots/04_mild_result_card.png)
![Insufficient result](FINAL_VISUALS/screenshots/05_insufficient_result_card.png)

## 7. Findings from the live test (honest)

| Finding | Severity | Detail |
|---|---|---|
| Grades in the browser match the batch CSV for the three files | OK | CONTROL / MILD / INSUFFICIENT_EVIDENCE |
| Web uses `standard_export=True` for all uploads | minor gap | The 44-nucleus PNG crop and `Nuc_H7_63X_9.jpg` are INSUFFICIENT in the CSV (non-standard export) but would be graded by the web. Could add a size/format check to the API |
| Web Controls are graded vs n = 11 (not leave-one-out) | expected | z-values differ slightly from the CSV; grade unchanged in the tested image |
| INSUFFICIENT card still shows likelihood bars for the candidate grade, and two near-identical grey pills ("INSUFFICIENT EVIDENCE", "INSUFFICIENT_EVIDENCE") | cosmetic | consider hiding bars when insufficient |
| Overview card text "33 exact-duplicate pairs" vs manifest's 8 removed copies / 17 groups among primaries | to check | probably counts pairs including alternate exports; wording should be reconciled |
| No automated frontend (component/E2E) test exists | gap | coverage is backend tests + typecheck/build + this scripted capture |

## 8. Reproduce
```powershell
cd E:\cornea\webapp\frontend; npm run build          # once
cd E:\cornea
.\.venv_app\Scripts\python.exe -m uvicorn corneascope_server.main:create_app --factory --app-dir webapp\backend --host 127.0.0.1 --port 8000
# open http://127.0.0.1:8000 → Nucleus Analysis → 8 · Severity (provisional) → Upload DAPI image(s) → Grade
```
Throwaway instance + screenshots: start the `corneascope-throwaway` configuration (port 8001), then
`python scripts\final_visuals_screenshots.py`.
