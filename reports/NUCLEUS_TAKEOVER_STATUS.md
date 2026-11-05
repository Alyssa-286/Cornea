# Nucleus takeover status (2026-11-05)

## Repository state at takeover

- Branch `main` at `fcb3b3f` (= `origin/main`, Adarsh's "Add Nucleus module…" commit). No fast-forward needed. Nothing reset, stashed or discarded.
- The previous Claude session's work was all **uncommitted** in the working tree: 16 modified files and 14 untracked files or
  folders (fine-tuning, task loader, compare/export CLIs, provenance, `hpc/nucleus/`, new tests, frontend/backend changes).
  It was audited in [`NUCLEUS_ADARSH_HANDOFF_AUDIT.md`](NUCLEUS_ADARSH_HANDOFF_AUDIT.md) and preserved as is.
- Nothing has been committed or pushed.

## Independently re-verified in this session

| Claim | Result |
|---|---|
| Research tests | `pytest -q tests` → **77 passed** (42 Adarsh + 35 previous session) |
| Backend tests | `pytest -q` in `webapp/backend` → **87 passed** (84 + 3 severity-routing) |
| 0 expert severity labels | **Confirmed.** Re-searched the repo, `datasets/archive` zip listing, `datasets/my ref`, and the text of all 21 slides of `Experimental  details and observation.pptx`. The slides contain qualitative **PAMR** observations ("disruption or moderately damaged PAMR", "intact") per condition, not Nucleus grades and not per-image labels |
| Dataset counts | 89 primary files → 81 unique (SHA-256); 77 leakage groups; 60 standard-format condition-pilot images (unchanged from the audit) |

## New evidence found in this session

1. **H1 series = one imaging session.** The CZI metadata (`scripts/nucleus_czi_metadata.py` →
   `datasets/Nucleus/manifests/nucleus_czi_metadata.csv`) shows all 25 H1 acquisitions on 2026-09-24 between 13:06 and 14:27.
   These are fields from very few corneas, not independent samples.
2. **Same objective ≠ same scale.** The "63X" H1 fields use zoom 0.5-2.0, which gives pixel sizes of 0.066-0.242 µm. The "40X"
   fields are 0.104 or 0.208 µm. Nuclear size in pixels is therefore not comparable across images without physical-scale resampling. The 7-day
   series JPGs carry no pixel size (CZI originals needed).
3. **Corneas per condition (from the slide deck):** Experiment 5 (7-day hypothermia) treated 3 corneas per arm. The fixation
   line reads "Hypo alone 1 cornea; 2 corneas Hypo + 2.5 mM Met; 1 cornea Hypo + 5 mM Met", with 5 kept for day 14. Slide 11
   says "Hypo alone 3 corneas (7 days)". So each condition's images come from **1-3 corneas**, and the slides disagree on
   the exact number. The effective sample size is corneas, not images. Mam must confirm (Questions Q8).

## Completed in this session

| Item | Location |
|---|---|
| CZI metadata extractor + manifest | `scripts/nucleus_czi_metadata.py`, `datasets/Nucleus/manifests/nucleus_czi_metadata.csv` |
| Expert annotation pack (xlsx with thumbnails, dropdowns, Questions and Specimens sheets; CSV template; 7 numbered contact sheets) | `scripts/nucleus_annotation_pack.py`, `datasets/Nucleus/annotations/` |
| Validated annotation importer (class vocabulary, annotator/date, duplicate-family and specimen consistency, disagreement handling, backup, gate report) + 6 tests | `scripts/nucleus_import_annotations.py`, `tests/test_nucleus_annotation_import.py` |
| Annotation guidelines with the questions for Mam | `datasets/Nucleus/annotations/nucleus_annotation_guidelines.md` |
| GPU preflight Slurm job (nvidia-smi/NVML, CUDA matmul, packages, checkpoints, data) | `hpc/nucleus/slurm/nucleus_preflight.slurm` |
| Tomorrow's runbook (both outcomes: labels arrive / labels do not) | `hpc/nucleus/NUCLEUS_HPC_TOMORROW_RUNBOOK.md` |
| Research documents | `reports/NUCLEUS_*` (see the list in `NUCLEUS_MINI_PROJECT_REVIEW.md`) |
| Literature review, 28 references verified against Crossref/arXiv | `reports/NUCLEUS_LITERATURE_REVIEW.md`, `reports/nucleus_literature_references.csv` |

## State of each component

| Component | State |
|---|---|
| Data audit, duplicates, leakage groups | Done (Adarsh), verified |
| Preprocessing | Done: DAPI plane, aspect-preserving pad + resize, no denoise or contrast change on model input; the same path is used in training and inference (exported in the bundle) |
| Augmentation | Done: 18-view catalogue; `standard8` policy; physical files saved for the condition pilot (480) and an unlabelled H1 preview (136). `final_train/<class>/` intentionally **empty** (no labels). Saved views per CV fold are indexed in `nucleus_fold_augmentation_index.csv` |
| Classical benchmark, frozen CNN/DINOv2 embeddings, ordinal LogReg | Done and verified (condition pilot reproduces macro-F1 0.676 ± 0.216, **not a severity result**) |
| Fine-tuning (ResNet18, EfficientNet-B0, MobileNetV3, ConvNeXt-T; CE/CORAL/CORN) | Code done; CPU smoke test only (meaningless metrics by design) |
| Compare / final / export / predictor | Done; fresh-process smoke tests pass; severity bundle requires ordered four classes |
| CorneaScope | Severity served only by a `task_id: severity` bundle; readiness tab, report download, hot-swap. No fake predictions |
| HPC package | Stages 00-10, 5 Slurm files, checkpoint staging, bundle builder, output verifier, guide and runbook. Not executed on SIT (no access from here) |

## Final verification (end of session, 2026-11-05)

| Check | Result |
|---|---|
| `pytest -q tests` | **84 passed** (77 + 7 new annotation/severity-path tests) |
| `pytest -q` in `webapp/backend` | **87 passed**; Nucleus subset 12 passed after the downloads-list edit |
| Frontend `npm run typecheck`, `npm run build` | clean; build OK |
| `validate_dataset.py --task severity` | exit 2, `TASK BLOCKED` (correct) |
| `validate_dataset.py --task condition` | exit 0, `DATASET OK`, `RECOMMENDED outer_folds: 5` |
| Annotation xlsx round trip (`--dry-run`) | 81 rows, 0 errors |
| Group bootstrap on the verified condition run | macro-F1 0.686, 95% CI [0.575, 0.794] (condition pilot; groups are duplicate families, not corneas) |
| Not done here | SIT preflight and jobs (no cluster access); visual check of the .pptx (no renderer installed) |

## Scientific blockers

1. **No expert severity labels (hard blocker).** Each class needs ≥ 2 (recommended ≥ 5) independent groups.
2. **No cornea IDs.** Without them, validation separates duplicate families only, not corneas. Results are then a feasibility pilot.
3. **Few corneas per condition (≤ 3).** Even with labels, generalisation to new corneas cannot be shown without more specimens.
4. **Scale heterogeneity** (zoom 0.5-2.0 at 63X). This is mitigated only partially (pixel size known for H1 only).

**Status: BLOCKED — EXPERT LABELS / DATA SUPPORT REQUIRED.** The pipeline and HPC package are ready to run the moment
labels pass the import gate.
