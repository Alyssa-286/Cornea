# Nucleus severity experiment protocol (pre-registered 2026-11-05, before any severity result exists)

This protocol is fixed before outer-fold results are seen. Any change after severity results exist must be logged in
the "Amendments" section with the date and the reason, and both versions must be reported.

## 1. Research question and objectives
- **Question:** can expert-graded severity of corneal endothelial damage (Control < Mild < Moderate < Severe) be predicted
  from DAPI nucleus fluorescence images of ex-vivo corneas?
- **Objective:** a reproducible, leakage-safe comparison of classical, deep-transfer, foundation-embedding and ordinal
  models, then export of the selected model to CorneaScope.
- **Primary hypothesis H1:** the selected model's grouped out-of-fold macro-F1 exceeds the dummy-stratified and
  magnification-only baselines.
- **Secondary hypotheses:** H2: frozen foundation embeddings (DINOv2) ≥ handcrafted texture features. H3: fine-tuning >
  frozen features. H4: ordinal models give lower ordinal MAE / higher QWK than nominal models. Secondary hypotheses are
  exploratory; no multiplicity-corrected confirmatory test is claimed.

## 2. Data
- **Unit of record:** one unique image (SHA-256), representative of its duplicate family.
- **Unit of independence:** the cornea (`specimen_id`) when recorded; otherwise the duplicate/near-duplicate family
  (leakage group). The two relations are merged by union-find, so neither is ever split across folds.
- **Inclusion:** primary-scope, standard-format (JPEG/8-bit, expected geometry) unique images with a verified label
  (class ∈ {Control, Mild, Moderate, Severe} + annotator + date) and no unresolved disagreement flag.
- **Exclusion:** byte-identical copies (kept as family members only), non-standard exports (PNG crops, 2082×1410 RGB,
  TIFF) unless the expert approves them, ungraded images, PAMR/ZO-1/other markers (never read).
- **Reference standard:** expert grades imported with `scripts/nucleus_import_annotations.py` (validated vocabulary,
  annotator, date; one grade per duplicate family; per-specimen consistency if grading is per cornea).
- **Feasibility gate:** ≥ 2 independent groups per class to run, ≥ 5 recommended. Below 5 per class, or with no
  `specimen_id`, results are reported as a **feasibility pilot**.

## 3. Preprocessing (frozen; same code in training, export and inference)
DAPI plane extraction (blue channel of the 3-channel export; 8/16-bit handled) → aspect-preserving pad to square → resize
(512 working size; 224 for CNN/DINOv2 inputs) → no denoising and no contrast change on model input → ImageNet
normalisation for pretrained networks. Quality metrics (saturation, Laplacian variance) are recorded, not used to filter
silently. The configuration is stored in every export bundle.
*Known limitation:* physical pixel size varies (0.066-0.242 µm at "63X"). Physical-scale resampling is deferred until
CZI originals are available for all series, and it is reported as an ablation where pixel size is known.

## 4. Augmentation (training folds only)
Catalogue of 18 label-preserving views (90/180/270° rotations, flips, ±5-15° rotations, 4% translation, 1.08× zoom,
±10% brightness/contrast, Gaussian noise σ = 0.01). No hue or channel changes, no elastic deformation. Policy `standard8`
= 8 views per training original (classical: saved files; fine-tuning: online, p = 0.8). Views inherit parent ID,
group, class, seed and fold. Validation originals are never augmented. Augmented views are never counted as samples.
Saved views for each CV training fold are indexed in `nucleus_fold_augmentation_index.csv`, which asserts that no
validation-group parent is present.

## 5. Splitting and model selection
- **Outer:** StratifiedGroupKFold, 5 folds × 3 seeds (42, 43, 44) over the independence groups. If any class has fewer
  than 5 groups, the fold count is reduced to the minimum group count per class (never below 2). Stage 01 prints
  `RECOMMENDED outer_folds: N`, the value is set in `nucleus_experiment.yaml` before stage 02, and it is recorded in every
  `run_provenance.json`. Identical folds are used for every model; stage 07 refuses to compare runs with different folds.
- **Inner:** hyperparameters by group CV inside the outer training fold (classical). Epoch count by early stopping on an
  inner 20% group hold-out (fine-tuning).
- **Inside folds only:** scaler/normaliser fitting, feature selection, hyperparameter search, augmentation, class
  weighting, calibration, thresholds and model selection.
- **No untouched test set:** too few corneas. This is stated as a limitation, and no "test accuracy" is reported.
- **Selection rule:** highest mean outer-fold macro-F1. Candidates within 0.01 of the top go to the lowest complexity
  (baselines < logistic/ordinal logistic < linear SVM < RBF SVM < trees/boosting; handcrafted < CNN embeddings < DINOv2
  < fine-tuned).
- **Final model:** refit on all labelled originals with the selected configuration (median CV epoch for fine-tuned
  models). It is exported and smoke-tested in a fresh process.

## 6. Metrics
- **Primary:** macro-F1 over the four classes (out-of-fold, mean ± SD across outer folds and seeds).
- **Secondary:** balanced accuracy; per-class precision, recall (sensitivity), F1 and specificity; confusion matrix; MCC;
  quadratic weighted kappa; mean absolute ordinal error; one-vs-rest ROC-AUC and PR-AUC; log loss and Brier score.
- **Reporting rules:** report the number of independent groups behind every per-class metric. Omit AUC for any class
  with < 2 positive groups in a fold. Never report metrics computed on augmented views.
- **Uncertainty:** fold-level SD across 15 outer folds, plus a **group-level bootstrap** (resample independence groups
  with replacement, 2,000 replicates) of OOF macro-F1, balanced accuracy, QWK and ordinal MAE for 95% percentile
  intervals (`scripts/nucleus_group_bootstrap.py`). With < 10 groups per class the
  interval is reported as indicative only.

## 7. Planned ablations (run only if the group counts support them)
1. Augmentation `none` vs `dihedral4` vs `standard8`.
2. Handcrafted vs frozen CNN vs frozen DINOv2 vs concatenation.
3. Handcrafted with vs without the unvalidated threshold-morphology features.
4. Frozen vs fine-tuned backbone (ResNet18, EfficientNet-B0).
5. Nominal (CE / LogReg) vs ordinal (Frank & Hall, CORAL, CORN).
6. 40X-only vs 63X-only vs pooled (only if each subset keeps ≥ 2 groups per class).
7. Magnification-only baseline (confound check).

## 8. Known limitations (declared in advance)
Few corneas per condition. No specimen IDs at protocol time. Condition is confounded with imaging session and
objective. Single-centre, single microscope. No external test set. Single annotator unless a second grader is provided.
JPG exports (lossy) for the 7-day series.

## 9. Reporting
CLAIM 2024 and TRIPOD+AI items are followed where applicable (checklist in
[`NUCLEUS_HPC_READINESS_REPORT.md`](NUCLEUS_HPC_READINESS_REPORT.md) §5). Following them supports transparency; it does
not by itself make the study publishable.

## Amendments
(none)
