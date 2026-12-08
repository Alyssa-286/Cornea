# Nucleus handoff audit: Adarsh's implementation and its continuation

Audit date: 2026-11-05. Baseline: `origin/main` at `fcb3b3f` ("Add Nucleus module: audit, augmentation, benchmark, export,
CorneaScope integration, HPC package", AdarshAdithya, 2026-11-05 17:14 +0530). This was fast-forwarded from `018a82c`; the
working tree was clean and nothing was overwritten. Remote `feature/nucleus-module` points at the same commit.

## 1. What Adarsh's commit contains (760 files, +26,438 lines)

- `src/cornea_ml/nucleus/`: inventory (SHA-256, pHash, rotation/flip-aware duplicate detection, leakage groups), imaging
  (DAPI blue-channel plane, aspect-preserving resize, quality checks), augmentation (deterministic microscopy-safe views),
  handcrafted features, frozen-encoder embeddings, leakage-safe benchmark, ordinal (Frank & Hall) model, predictor.
- `scripts/nucleus_{audit,augment,benchmark,export,reports}.py`: the five pipeline stages.
- `datasets/Nucleus/`: manifests, annotation template and instructions, augmented images, splits, reports, contact sheets,
  and 11 archive Controls materialised with SHA-256 verification.
- `exports/nucleus_final_export(.zip)`: a condition-pilot bundle (DINOv2-small + handcrafted, logistic regression).
- `webapp/`: `/api/nucleus/*` routes (`corneascope_server/nucleus.py`), a 9-tab `Nucleus.tsx` page, and tests.
- `scripts/hpc/`: one all-in-one sbatch job, a submit wrapper, preflight, venv setup, the Windows bundle builder, and pins.
- `docs/HPC_NUCLEUS_RUNBOOK.md`, `reports/NUCLEUS_DEMO_REPORT.md`.

## 2. Status matrix

"Verified working" means re-run or re-tested on this workstation on 2026-11-05. The commands are in section 4.

| Area | Already implemented (Adarsh) | Verified working | Remaining / done in this continuation |
|---|---|---|---|
| Dataset audit | 89 primary files → 81 unique (SHA-256); exact + near-duplicate (pHash ≤ 8 or dihedral corr ≥ 0.92) families; 77 leakage groups; contact sheets; exclusions with reasons | Yes: manifest tests pass; stage 01 re-hashes all 89 primary files with **0 missing / 0 mismatched** | **Added** `nucleus_group_manifest.csv` (77 groups) and `nucleus_label_manifest.csv` (81 rows, all `unlabelled`) via `scripts/nucleus_manifests.py` |
| Image preprocessing | Blue-channel DAPI plane, 8/16-bit handling, pad-to-square, BOX resize, no denoise or contrast change on model input, config exported | Yes: format/aspect tests pass | No change needed. The fine-tuning path reuses the same `preprocess()` plus ImageNet normalisation, documented in the export |
| Image augmentation | 18-view catalogue; `standard8` policy; 480 training views (60 originals × 8) + 136 unlabelled H1 preview views; parent-linked manifest; seeds | Yes: reproducibility and parent tests pass. Note: the commit message's "616 training-only files" includes the 136 **unlabelled preview** files, which are not training data | **Added** `nucleus_fold_augmentation_index.csv` (5,760 rows: which saved views belong to each of the 15 CV training folds; asserts that no validation-group parent appears). Created `augmented/final_train/{Control,Mild,Moderate,Severe}/` (empty: no verified labels). Online augmentation for fine-tuning uses the same catalogue |
| Label handling | Template (`nucleus_labels.csv`, 81 unique images), instructions, verification rule (class + annotator + date), in-app annotation table, severity gate and blocker | Yes: **0 verified severity labels** in the repo, confirmed | Severity labels are the **hard blocker**. Gate logic moved to `cornea_ml/nucleus/tasks.py` (single definition); `specimen_id` now merges into validation groups |
| Data splitting | StratifiedGroupKFold(5) × 3 seeds over leakage groups; `test.csv` intentionally empty (no independent specimen set) | Yes: no group crosses folds (tests + stage 01 check) | Seeds and folds are now CLI/config parameters, identical across classical and fine-tuning runs; stage 07 refuses to compare runs with different folds |
| Classical ML | LogReg, linear/RBF SVM, RF, ExtraTrees, HistGB, XGBoost, ordinal LogReg (severity); nested tuning; tie rule; majority and magnification baselines | **Yes: reproduced exactly.** Re-run on this laptop selects `dinov2_small+handcrafted / logreg`, macro-F1 **0.676 ± 0.216** (944 s, CPU), identical to his recorded result | Benchmark now writes `run_provenance.json` and `COMPLETE`, has `--features-only`, `--seeds/--folds`, and `--no-update-dataset-files` (HPC runs must not rewrite `datasets/`). The hard-coded "local CPU (Intel i5…)" compute string is replaced by real provenance |
| Deep learning | **Frozen** ResNet18 / EfficientNet-B0 / MobileNetV3 embeddings only; no fine-tuning | n/a | **Added** `cornea_ml/nucleus/finetune.py` + `scripts/nucleus_finetune.py`: fine-tuning of ResNet18, EfficientNet-B0, MobileNetV3-Large and ConvNeXt-Tiny; inner-group-hold-out early stopping; AMP; per-fold atomic results; per-epoch resume. Verified: CPU smoke test plus offline build of all 4 archs × 3 heads |
| Foundation-model embeddings | DINOv2-small (pinned repo-local checkpoint `ed25f3a3…`, CLS + mean patch) with LogReg / linear SVM / RBF SVM | Yes (part of the reproduced run) | Stage 04 exports the embeddings as a checksummed `.npz`. No microscopy-specific encoder was added: none is cached locally, and downloading large checkpoints without a licence/compatibility review was out of scope |
| Ordinal classification | Frank & Hall cumulative LogReg, QWK, ordinal MAE (severity only) | Yes (unit test) | **Added** CORAL and CORN heads for fine-tuning (stage 06; severity only; rejected for the nominal condition task) |
| Validation | Repeated group CV; OOF predictions; per-class metrics; ROC/PR-AUC; MCC; no test score claimed | Yes | Fine-tuning reports the same summary schema, so `scripts/nucleus_compare.py` ranks both families on one rule |
| HPC scripts | One monolithic sbatch (preflight → audit → augment → tests → severity gate → condition classical benchmark), safe submit wrapper, preflight | Not run (HPC unavailable to Adarsh; no SIT access from this workstation) | **Added** `hpc/nucleus/`: config YAML, 00-10 stage scripts with stage markers, 4 Slurm files (prep / classical / fine-tune array / final), dependency-chain helper, checkpoint staging/verification, dataset validator, output collector and verifier, execution guide. Stages 01-09 dry-run locally under bash (section 4) |
| HPC dependencies | Pinned requirements identical to the laptop venv; CPU-wheel default with `CORNEA_TORCH_INDEX` for CUDA | Pins match `.venv_app`. This workstation's venv lacked `torchvision` and `xgboost`; installed from `requirements-nucleus.txt` | `hpc/nucleus/requirements-hpc.txt` and `environment.yml` reference the same pins (no second copy). Preflight also verifies ConvNeXt weights and runs a CUDA matmul |
| Model export | Self-contained, checksummed condition-pilot bundle; code renamed `cornea_nucleus`; fresh-process smoke test | Yes: export tests pass; bundle loads in the app | **Added** `scripts/nucleus_export_final.py` (task-generic; classical **or** fine-tuned winner; manifest declares `task_id`, `model_kind`, provenance). Both paths were exported and passed fresh-process smoke tests locally. The predictor gained `torch_finetune` support and refuses severity bundles without the ordered four classes |
| CorneaScope integration | 9-tab Nucleus page, isolated model loading, gated severity (always 409), annotation workflow, report downloads; PAMR pages unaffected | Yes: 84 backend tests passed before changes; pages render | Severity is now served **only** by a bundle declaring `task_id: severity` with ordered classes, never by the condition pilot or a PAMR model. **Added** a Readiness tab (`/api/nucleus/pipeline`), a downloadable analysis report (`/api/nucleus/report.md`), task-aware Models/Inference wording, and safe bundle hot-swap (purges a previously imported `cornea_nucleus`) |
| Tests | 42 research + 84 backend tests; frontend typecheck/build | Yes, baseline re-run: 42 passed, 84 passed | **Added** `tests/test_nucleus_pipeline.py` (35 tests) and `webapp/backend/tests/test_nucleus_severity_routing.py` (3 tests). Final counts are in section 4 |

## 3. Defects or risks found in the handoff (fixed)

1. On HPC, `scripts/nucleus_benchmark.py` always rewrote `datasets/Nucleus/splits/*` and `nucleus_split_manifest.csv`. A
   severity run would also have described the splits as the condition pilot. Fixed: `--no-update-dataset-files`, which the
   HPC stages always pass, and a task-aware README path.
2. The benchmark recorded `"compute": "local CPU (Intel i5-12450H …); SIT HPC not used"` for every run, including HPC runs.
   Replaced by provenance (host, Slurm job, GPU).
3. Seeds and fold counts were hard-coded in the benchmark, so a config change would have produced non-comparable runs
   unnoticed. They are now parameters, and stage 07 checks fold identity.
4. The HPC bundle took torchvision weights only from the builder's user cache, did not include ConvNeXt, recorded no git
   commit and had no per-file checksums. Fixed in `scripts/hpc/make_nucleus_hpc_bundle.ps1` (now adds `GIT_COMMIT` and
   `SHA256SUMS.bundle.txt`; stage 01 verifies them).
5. The CorneaScope severity flag was a hard-coded `False`, so a validated severity bundle could never have been served. It is
   now derived from the bundle manifest, with strict class-order checks.
6. `docs/HPC_NUCLEUS_RUNBOOK.md` used Adarsh's local path (`C:\Users\Adarsh\Projects\cornea`). It now points to the new guide.

## 4. Commands run and results (this workstation, 2026-11-05)

| Command | Result |
|---|---|
| `git fetch --all --prune`; `git pull --ff-only origin main` | `018a82c → fcb3b3f`, fast-forward, clean tree |
| `pytest -q tests` (before changes) | 42 passed |
| `pytest -q` in `webapp/backend` (before changes) | 84 passed |
| `scripts/nucleus_benchmark.py --task condition --no-update-dataset-files --output-root runs/verify_condition` | selected `dinov2_small+handcrafted/logreg`, macro-F1 0.676 ± 0.216 (matches the recorded run) |
| `scripts/nucleus_benchmark.py --task severity …` | blocked: 0 verified labels, every class 0 groups (expected) |
| `hpc/nucleus/scripts/stage_checkpoints.py` | 4 torchvision weights downloaded and verified + DINOv2 verified (`CHECKPOINTS OK`) |
| `scripts/nucleus_finetune.py --task condition --arch resnet18 --smoke` (+ resume re-run) | pipeline OK; resume skipped the completed folds. Smoke metrics are meaningless by design (18 images, 2 epochs, 128 px) |
| compare → `--final` → `nucleus_export_final.py` (fine-tuned path, smoke) | fresh-process smoke test passed (max probability diff 4.6e-7) |
| compare → `nucleus_export_final.py` (classical path, verified run) | fresh-process smoke test passed (max probability diff 5.0e-7) |
| HPC stage dry run 01→10 under Git Bash (condition task, 1 seed × 3 folds, ResNet18, 2 epochs, CPU; tiny config in the scratchpad) | all stages `done`; comparison, final, export (smoke test passed), `sha256sum -c` OK; collected archive verified with `verify_outputs.py` (98/98 files). Found and fixed during the dry run: a CRLF `.sha256` on Windows, a self-referencing `.running` marker in the checksum manifest, and stale `.failed` markers surviving a re-run |
| `CORNEA_TASK=severity bash hpc/nucleus/scripts/01_dataset_validation.sh` | exit 2, `01_dataset_validation.blocked`: dependent jobs would not start (expected) |
| `scripts/hpc/make_nucleus_hpc_bundle.ps1`, then unzip + `sha256sum -c SHA256SUMS.bundle.txt` (cluster simulation) | 266 files, 356.7 MB, `BUNDLE FILES OK`, `GIT_COMMIT` present (flagged uncommitted changes at build time). The local bundle was deleted afterwards; rebuild it after committing |
| `pytest -q tests` (after changes) | **77 passed** (42 existing + 35 new) |
| `pytest -q` in `webapp/backend` (after changes) | **87 passed** (84 existing + 3 new) |
| Frontend `npm run typecheck`, `npm run build` | clean; build OK |
| Browser check (throwaway local instance with its own data dir and generated test accounts) | Readiness, Models, Inference and Report tabs render; storage dashboard renders; `/api/units` and `/api/dashboard` return 200 |

## 5. What remains

1. **Expert severity labels:** blocks the research objective. At least 2 (ideally 5+) independent groups per class, with
   annotator, date and, where known, `specimen_id`. No label was inferred from conditions, filenames or model output.
2. **HPC execution** (by the user): `hpc/nucleus/NUCLEUS_HPC_EXECUTION_GUIDE.md`. Track A (condition pilot) can run now;
   Track B (severity) after annotation.
3. **After the HPC run:** verify the outputs, confirm the selection, integrate the severity export as
   `exports/nucleus_final_export` (moving the condition pilot to `exports/nucleus_condition_pilot_export`), and write
   `reports/NUCLEUS_FINAL_DEMO_REPORT.md`.
4. No independent test set exists (no specimen IDs; each condition imaged in its own session). No generalisation across
   corneas can be claimed until specimen-level metadata exists.
