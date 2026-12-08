# Nucleus dataset

Source of truth: the original images in this folder (never modified). Everything else is generated and reproducible:

```
datasets/Nucleus/
  deekshaakka/            H1 series, 25 original JPGs (17 unique)
  Control/40x/            11 controls, hash-verified copy of the archive member Nucleus/Control/40x/Control 40X.zip
  Hypo/ Hypo+Met/ MET/    7-day series (originals)
  annotations/            nucleus_labels.csv (expert severity template), annotation_instructions.md
  manifests/              nucleus_image_manifest.csv, nucleus_duplicate_audit.csv, nucleus_augmentation_manifest.csv,
                          nucleus_split_manifest.csv, nucleus_control_materialisation.csv,
                          nucleus_group_manifest.csv (one row per leakage group), nucleus_label_manifest.csv (label status),
                          nucleus_fold_augmentation_index.csv (saved views per CV training fold)
  splits/                 train.csv, validation.csv, test.csv (empty by design - see splits/README.md)
  augmented/              condition_pilot_train/, unlabeled_preview/, final_train/<class>/ (empty until severity labels exist)
  reports/                audit, augmentation, model comparison, model card, metrics, contact sheets
```

Reproduce (project root, `.venv_app`):

```
python scripts/nucleus_audit.py
python scripts/nucleus_augment.py
python scripts/nucleus_manifests.py
python scripts/nucleus_benchmark.py --task condition
python scripts/nucleus_benchmark.py --task severity      # writes the blocker until labels exist
python scripts/nucleus_export.py
python scripts/nucleus_reports.py
```

Condition labels are experimental conditions from the documented folders, not severity grades. Four-class Nucleus severity (Control / Mild / Moderate / Severe) is not available: no expert-verified severity labels exist yet. Predictions are disabled until labels are supplied and a leakage-safe evaluation passes.
