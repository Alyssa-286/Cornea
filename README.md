# Corneal endothelial microscopy classification

This repository contains an auditable pipeline for PAMR/ZO-1 microscopy data. Its primary target is four-class damage severity (`Control`, `Mild`, `Moderate`, `Severe`). The supplied workspace has no verified image-level annotations for that target, so severity fitting is blocked until experts fill `manifests/severity_labels_template.csv`.

The ZIP has a separate exploratory PAMR task with folder targets `h7`, `hm7`, and `m7`. It predicts source-folder group only. It is not four-class severity grading and cannot establish that the model grades cellular damage.

## Repository structure

```
datasets/                 raw research data, kept separate from code (see datasets/README.md)
  archive/                original audited ZIP (drive-download-20261026T090122Z-1-001.zip)
  PAMR/  Nucleus/         extracted microscopy images
  my ref/                 reference material (CZI stacks, JPG exports, slides)
src/cornea_ml/            research pipeline: archive reading, features, models, evaluation
scripts/                  audit, training, prediction and HPC launch scripts
tests/                    tests for the research pipeline
configs/cornea.yaml       pipeline configuration (archive and dataset locations)
manifests/                audited image manifests and the severity-label template
runs/                     local training runs
reports/                  data audit and the HPC campaign (results, model card, erratum, logs)
exports/                  exported, checksummed model bundle (+ verified extraction)
app/                      Streamlit research dashboard (its inference wrapper is reused by webapp/)
webapp/                   CorneaScope mobile PWA: FastAPI backend + React frontend (see webapp/README.md)
docs/                     HPC runbook
legacy/server_api_draft/  earlier unfinished API draft, kept for reference only
```

Manifest `relative_path` values for extracted workspace images are relative to `datasets/`. Historical reports and run logs keep the paths that were recorded at the time.

## Nucleus four-class severity AI (Control / Mild / Moderate / Severe) — study `sev3`

The real Nucleus images contain no Mild / Moderate / Severe examples and no expert grades, so a **synthetic damage
benchmark** was built: every real, gradable DAPI micrograph (77) is re-rendered at all four grades by a
literature-based damage model (`src/cornea_ml/nucleus/synth.py`). The model covers clustered cell loss,
compensatory enlargement, pleomorphism, pyknosis, karyorrhexis, irregular nuclei and fading. Controls go through the
same pipeline with zero damage. Optionally, a DDPM trained on the real micrographs harmonises the images (SDEdit).
19+ models were compared on SIT HPC with folds grouped by real micrograph: rule-based, morphometrics, frozen DINOv2
S/B/L, and fine-tuned ConvNeXt / EfficientNet / ViT with CE or CORN ordinal heads. The selected model is
exported to `exports/nucleus_severity_ai/` and served by CorneaScope (**Nucleus Analysis → 8 · Severity AI
(4-class)**, `POST /api/nucleus/severity/ai`).

* Report: [`reports/NUCLEUS_SEV3/NUCLEUS_FOUR_CLASS_SEVERITY_REPORT.md`](reports/NUCLEUS_SEV3/NUCLEUS_FOUR_CLASS_SEVERITY_REPORT.md)
* Demo guide: [`docs/NUCLEUS_SEV3_DEMO_GUIDE.md`](docs/NUCLEUS_SEV3_DEMO_GUIDE.md); held-out demo images: `datasets/Nucleus/synthetic_demo/`
* Evidence status: **synthetic benchmark**. Scores measure recovery of synthetic damage grades on unseen
  micrographs, not agreement with expert grading of real damaged tissue.

## Nucleus module (independent of PAMR)

`src/cornea_ml/nucleus/` + `scripts/nucleus_*.py` audit, augment, benchmark and export the Nucleus (DAPI) images; CorneaScope shows the
whole workflow under **Nucleus Analysis**. See `datasets/Nucleus/README.md` and `reports/NUCLEUS_DEMO_REPORT.md`. No expert severity labels
exist, so the four-class severity model is blocked (`datasets/Nucleus/reports/nucleus_severity_training_blocker.json`); the exported
model `exports/nucleus_final_export.zip` is an explicitly labelled *experimental-condition* pilot (Control / Hypo / Hypo+Met / Met).

```powershell
.venv_app\Scripts\python.exe scripts/nucleus_audit.py
.venv_app\Scripts\python.exe scripts/nucleus_augment.py
.venv_app\Scripts\python.exe scripts/nucleus_benchmark.py --task condition
.venv_app\Scripts\python.exe scripts/nucleus_benchmark.py --task severity
.venv_app\Scripts\python.exe scripts/nucleus_export.py
.venv_app\Scripts\python.exe scripts/nucleus_reports.py
.venv_app\Scripts\python.exe -m pytest tests/test_nucleus.py tests/test_nucleus_pipeline.py -q
```

Extra packages: `requirements-nucleus.txt` (torchvision, xgboost) on top of `webapp/backend/requirements.txt`.

**HPC (severity benchmark incl. fine-tuned CNNs):** `hpc/nucleus/` holds the staged Slurm package. Follow
[`hpc/nucleus/NUCLEUS_HPC_EXECUTION_GUIDE.md`](hpc/nucleus/NUCLEUS_HPC_EXECUTION_GUIDE.md). New entry points:
`scripts/nucleus_finetune.py` (ResNet18 / EfficientNet-B0 / MobileNetV3 / ConvNeXt-Tiny with CE, CORAL or CORN heads),
`scripts/nucleus_compare.py` (integrity-checked cross-family selection), `scripts/nucleus_export_final.py` (task-generic
export) and `scripts/nucleus_manifests.py` (group / label / fold-augmentation manifests). Handoff status:
[`reports/NUCLEUS_ADARSH_HANDOFF_AUDIT.md`](reports/NUCLEUS_ADARSH_HANDOFF_AUDIT.md).

## Environment

The code runs its audit and NumPy baseline with Python, NumPy, Pillow, and Matplotlib. Scikit-learn enables the additional logistic regression, linear and RBF SVM, Random Forest, Extra Trees, and histogram gradient boosting candidates. Frozen visual embeddings need a local compatible checkpoint plus PyTorch and Transformers. Downloads are disabled unless explicitly enabled with a pinned commit revision in the embedding API.

```powershell
python -m pip install -r requirements.txt
```

The currently available workstation environment may be offline and may not contain scikit-learn or PyTorch. In that case the pilot records the unavailable candidates and can still run its NumPy logistic and RBF kernel-ridge baselines. The kernel-ridge baseline is not an SVM.

## Phase 1: audit the ZIP

Run from the project root:

```powershell
python scripts/audit_dataset.py --archive .\datasets\archive\drive-download-20261026T090122Z-1-001.zip --project-root .
```

This reads the ZIP and nested ZIP in memory, validates member paths, hashes every image, flags exact/perceptual duplicate groups, inventories dimensions/formats/frames, makes the contact sheet, and writes:

- `reports/data_audit.json`
- `reports/data_audit.md`
- `reports/contact_sheet.jpg`
- `manifests/images.csv`
- `manifests/severity_labels_template.csv`

Animated images are kept as one image sample; the audited GIF's first frame is the documented representative frame. Its frame count remains in the manifest.

## Phase 2: verify severity labels

Experts must enter exactly one of `Control`, `Mild`, `Moderate`, or `Severe` for each included image. Add donor/animal, cornea/specimen, and field identifiers when known. Do not translate treatment groups or the `h7`/`hm7`/`m7` folders into severity labels.

```powershell
python scripts/train_severity.py --archive .\datasets\archive\drive-download-20261026T090122Z-1-001.zip --project-root . --annotations .\manifests\severity_labels_template.csv
```

The command defaults to PAMR and ignores other markers while validating that task. Use `--marker ZO-1` for a separate ZO-1 experiment; marker images are never pooled. Until every eligible image for that marker has a valid expert label and all four classes have at least two duplicate-separated groups, the command writes `reports/severity_training_blocker.json` and does not fit a severity model. When those conditions are met, it runs the same nested benchmark and writes a marker-specific run under `runs/`.

## Phase 3: run the exploratory PAMR group pilot

```powershell
python scripts/train_group_pilot.py --archive .\datasets\archive\drive-download-20261026T090122Z-1-001.zip --project-root . --output-root .\runs --seed 42
```

The pilot accepts only PAMR images inside the archive's `PAMR/Hypo/7 day hypo/{40x,63x}/{h7,hm7,m7}` folders. Nucleus controls are excluded. It uses image content; paths and filenames are retained only for provenance. Duplicate clusters remain in one fold. It uses nested grouped cross-validation, fits imputation/scaling within each training fold, selects by mean outer-fold macro-F1, and writes each completed model/fold atomically so a matching run can resume:

```powershell
python scripts/train_group_pilot.py --archive .\datasets\archive\drive-download-20261026T090122Z-1-001.zip --project-root . --output-root .\runs --resume .\runs\pamr_group_pilot_<run-id>
```

Each run is created under a unique `runs/pamr_group_pilot_*` directory. It includes the serialized full preprocessing/model pipeline, model provenance and limitations, training manifest, split assignments, out-of-fold predictions and probabilities, metrics, comparison tables, confusion matrix, plots, feature schema, and feature quality diagnostics.

## Inference

The saved pipeline predicts the three exploratory folder groups. It does not predict severity.

```powershell
python scripts/predict.py --model .\runs\pamr_group_pilot_<run-id>\selected_pipeline.pkl --input .\PAMR\Hypo\MT\image.jpg --output .\predictions.csv
```

Use a directory for batch inference. GIF inference uses frame zero, matching training.

## HPC

See [docs/HPC_RUNBOOK.md](docs/HPC_RUNBOOK.md) for non-destructive SIT checks, archive transfer, and the `srun` launch path. The GPU is requested for compatible embedding work; the handcrafted group pilot itself is CPU-based.

## Scientific limits

- Folder-group performance is not severity performance.
- The archive does not provide animal/cornea/field IDs; folds group only detected duplicate clusters.
- The 11 nested Nucleus controls are audited but excluded from the PAMR pilot.
- Morphology descriptors describe the thresholded bright signal; they are not validated cell-instance segmentation. Cell counts, polygon distributions, and cell-boundary continuity are not reported as measured features.
- A local run is not an HPC run, an independent validation set, or clinical evidence.
