# Completed, partial and pending work (2026-11-06)

## A. Completed and demonstrated

| Item | Evidence |
|---|---|
| Dataset audit: 89 → 81 unique, duplicates, magnification, quality, leakage groups | manifests; `tests/test_nucleus.py` |
| DAPI-only channel identity verified from pixels | dataset profile §4 |
| CZI metadata for H1 (pixel size, session) | `nucleus_czi_metadata.csv` |
| Scale-adaptive nuclear segmentation + 7 scale-free indicators | `severity_rules.py`; 5 unit tests |
| Provisional grades for all 81 images, reproducible | CSV; in-memory re-run 81/81 |
| Visual review pack (overlays, contact sheets, HTML) | `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/` |
| API `POST /api/nucleus/severity/provisional` | 3 backend tests + live run |
| Validated route stays blocked (409) | routing tests + live run |
| Severity (provisional) tab in the browser with real uploads | screenshots 02–07 |
| Expert annotation workbook + validated importer | xlsx; 7 importer tests |
| Condition pilot trained on SIT HPC, exported, checksummed, served | HPC report; SHA-256 match |
| Tests: research 89, backend 90, frontend typecheck/build | logs in `FINAL_VISUALS/test_logs/` |
| Final documentation, visuals, deck, one-page summary | this delivery |

## B. Partially complete or needing verification

| Item | What is missing |
|---|---|
| Provisional grading | cut-offs not expert-validated; no agreement statistics |
| Segmentation | no manual ground truth; known split/merge/miss errors |
| Browser upload | tested via the real file input with automation, not via a manual OS dialog; no automated frontend tests |
| API vs batch parity | API treats every upload as a standard export; Controls not leave-one-out in the web |
| Calibrated density | H1 only |
| Ordinal heads (CORAL/CORN) | tested on synthetic labels only |
| Deployment | runs locally (Uvicorn); no production hosting, monitoring or model registry |

## C. Pending

| Task | Why | Responsible | Inputs | Output | Priority | Depends on |
|---|---|---|---|---|---|---|
| Mam's independent image-level grades (81 images) | only source of ground truth | Mam (supervising expert) | annotation workbook | returned xlsx | **P0** | — |
| Decide grading basis: nuclear signs acceptable, or PAMR/ZO-1 required | defines what "severity" means | Mam + team | workbook "Questions" sheet | written decision | **P0** | — |
| Per-cornea specimen IDs | grouping, leakage-safe evaluation | lab | lab records | IDs in manifest | **P0** | — |
| Import grades + rule-vs-expert agreement (QWK, confusion matrix) | first real severity evaluation | project team | returned workbook | `nucleus_import_annotations.py`, agreement report | P1 | Mam's grades |
| PAMR / ZO-1 images of the same fields | junction damage is the lab's readout | lab | CZI originals | aligned multi-channel dataset | P1 | lab |
| CZI originals for the 7-day series and Controls | pixel size, sessions | lab | CZI files | calibrated density for all | P1 | lab |
| Better acquisition design (Controls and treated in the same session/objective) | removes the main confound | lab | new imaging | unconfounded data | P1 | lab capacity |
| Enough examples of all four grades (incl. MODERATE/SEVERE) | four-class learning | lab + Mam | more samples / damage models | balanced labelled set | P1 | grades |
| Second grader / adjudication | inter-rater reliability | second expert | same workbook | κ between graders | P2 | Mam's grades |
| Group-aware expert-labelled training set | leakage-safe training | team | grades + IDs | manifest with folds | P2 | above |
| Four-class model comparison (classical, frozen deep, CNN, ordinal) | choose a model | team (HPC stages 01–09 `task: severity`) | labelled set | comparison report | P2 | labelled set |
| Independent held-out specimens | honest generalisation estimate | lab + team | new corneas | test-set metrics | P2 | model |
| Calibration and uncertainty evaluation | trustworthy confidence | team | held-out predictions | reliability diagrams, ECE | P3 | held-out set |
| Production deployment | real use | team | validated bundle | `task_id=severity` bundle served on `/severity/predict` | P3 | all above |
| Small fixes found today | parity and UX | team | — | API export-format check; hide bars when insufficient; reconcile duplicate wording | P3 | — |
