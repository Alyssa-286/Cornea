# NUCLEUS DEMO REPORT - CorneaScope Nucleus module

Date of run: 20261105T110625Z · Run: `runs/nucleus_condition_20261105T110625Z` · Compute: local CPU (Intel i5-12450H, 16 GB RAM, no CUDA); SIT HPC not used

## 1. Objective

Make the Nucleus (DAPI) module a complete, scientifically defensible workflow: dataset audit -> augmentation -> preprocessing ->
algorithm comparison -> validated model -> inference -> report, with four-class severity (Control < Mild < Moderate < Severe) as the
target. Nucleus is independent of PAMR.

## 2. Dataset inventory

89 primary Nucleus files (25 H1/deekshaakka, 11 archive controls,
the rest from the 7-day Hypo / Hypo+Met / MET folders) plus 42 alternate H1 exports kept for reference.
Full table: `datasets/Nucleus/reports/nucleus_dataset_audit.md`, figure `datasets/Nucleus/reports/nucleus_dataset_summary.png`.

## 3. Unique samples

81 unique primary images by SHA-256; 60 are model-eligible
(standard 1024 x 1024 RGB JPEG with a documented condition), forming 56 leakage groups.
By magnification (unique): {"40X": 32, "10X": 1, "20X": 1, "63X": 46, "unknown": 1}.

## 4. Duplicates and related images

33 exact-duplicate pairs (8 H1 `_MIP` copies + 25 `my ref` copies), 21 near-duplicate
pairs (17 alternate H1 renderings + 4 same-field re-acquisitions). H1: 25 files -> 17 unique fields. No specimen IDs exist.

## 5. Severity labels

**0 verified.** Status: `blocked` (`datasets/Nucleus/reports/nucleus_severity_training_blocker.json`). No four-class
severity model was trained and none is claimed. The annotation template, instructions, in-app annotation workflow, readiness checks,
ordinal model (cumulative logistic) and QWK/MAE metrics are implemented and tested so training starts as soon as labels exist.

What *is* documented is the **experimental condition** of each folder. The demo model is therefore an explicitly labelled
**exploratory condition pilot** (Control / Hypo / Hypo+Met / Met), never presented as severity.

## 6-8. Augmentation

18 microscopy-safe transforms implemented (rotations 90/180/270, h/v flips, flip+rotation, +-5/10/15 deg with reflect padding,
translation, zoom, brightness, contrast, noise). Training policy `standard8` = 8 views per original. Originals: 60 training
+ 17 unlabelled H1 preview. **Generated images: 616** (training-only, never independent
samples, never in validation). Details: `datasets/Nucleus/reports/nucleus_augmentation_report.md`.

## 9. Preprocessing

DAPI = blue channel; aspect-preserving pad + area resize to 512 px; encoders receive 224 px without centre crop; no denoising;
normalisation fitted inside training folds only. Handcrafted descriptors: intensity, GLCM, Gabor, LBP, HOG, Otsu-mask morphology
(156 features).

## 10. Models evaluated

Feature sets: handcrafted, frozen DINOv2-small (project-local checkpoint), frozen ResNet18, EfficientNet-B0, MobileNetV3-Large
(torchvision ImageNet weights), DINOv2 + handcrafted. Classifiers: logistic regression, linear SVM, RBF SVM, Random Forest, Extra Trees,
HistGradientBoosting, XGBoost. Baselines: majority class, magnification-only. Total 37 candidates + baselines + ablations.

| features | classifier | macro-F1 | balanced acc. |
|---|---|---|---|
| dinov2_small+handcrafted | linear_svm | 0.683 +- 0.190 | 0.707 |
| dinov2_small+handcrafted | logreg | 0.676 +- 0.216 | 0.703 |
| resnet18 | rbf_svm | 0.592 +- 0.141 | 0.614 |
| efficientnet_b0 | linear_svm | 0.578 +- 0.125 | 0.600 |
| resnet18 | linear_svm | 0.575 +- 0.134 | 0.600 |
| efficientnet_b0 | logreg | 0.566 +- 0.122 | 0.588 |
| dinov2_small | logreg | 0.566 +- 0.171 | 0.602 |
| resnet18 | logreg | 0.548 +- 0.140 | 0.567 |
| resnet18 | random_forest | 0.544 +- 0.131 | 0.578 |
| efficientnet_b0 | rbf_svm | 0.532 +- 0.108 | 0.554 |
| efficientnet_b0 | random_forest | 0.532 +- 0.093 | 0.555 |
| efficientnet_b0 | xgboost | 0.528 +- 0.103 | 0.548 |

(top 12 shown; full table `datasets/Nucleus/reports/nucleus_model_comparison.csv`)

## 11. Selected algorithm

**dinov2_small+handcrafted + logreg** `{"C": 0.1}`. highest mean outer-fold macro-F1 (0.683); 2 candidate(s) within 0.01 resolved by pre-declared complexity order (simpler model/feature set preferred).

## 12. Validation strategy

StratifiedGroupKFold(5) x 3 repeats (seeds [42, 43, 44]); inner StratifiedGroupKFold(3) for hyper-parameters. leakage groups = exact-duplicate + near-duplicate (same-field) families; specimen/cornea IDs are not recorded. standard8 views of outer-train images only; validation uses untouched originals. Hyper-parameters never see the outer validation fold.

## 13. Training results (NOT generalisation)

Macro-F1 1.000, balanced accuracy 1.000 on the final model's own training originals.

## 14. Validation (cross-validation) results

| metric | value |
|---|---|
| mean outer-fold macro-F1 | 0.676 +- 0.216 |
| mean outer-fold balanced accuracy | 0.703 |
| pooled OOF macro-F1 (mean of 3 repeats) | 0.686 |
| pooled OOF balanced accuracy | 0.690 |
| pooled OOF MCC | 0.646 |
| macro ROC-AUC (OvR, seed 42) | 0.847 |
| macro PR-AUC (OvR, seed 42) | 0.659 |
| majority baseline macro-F1 | 0.159 |
| magnification-only baseline macro-F1 | 0.221 |
| QWK / ordinal MAE | not applicable (nominal conditions) |

## 15. Test results

None. No independent cornea/specimen group exists (no specimen IDs; each condition was imaged in its own session). No held-out test score is reported.

## 16. Confusion matrix (out-of-fold, repeat seed 42; rows = recorded condition)

| recorded \ predicted | Control | Hypo | Hypo+Met | Met |
|---|---|---|---|---|
| Control | 10 | 0 | 0 | 1 |
| Hypo | 0 | 1 | 4 | 2 |
| Hypo+Met | 2 | 2 | 7 | 3 |
| Met | 1 | 1 | 1 | 25 |

Image: `datasets/Nucleus/reports/nucleus_confusion_matrix.png`.

## 17. Per-class results (out-of-fold, seed 42)

| class | precision | recall | F1 | n | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Control | 0.769 | 0.909 | 0.833 | 11 | 0.983 | 0.927 |
| Hypo | 0.250 | 0.143 | 0.182 | 7 | 0.674 | 0.236 |
| Hypo+Met | 0.583 | 0.500 | 0.538 | 14 | 0.806 | 0.544 |
| Met | 0.806 | 0.893 | 0.847 | 28 | 0.924 | 0.930 |

## 18. Limitations

* No expert severity labels -> no severity model. The condition pilot is not a severity grade.
* No cornea/specimen IDs -> validation is at image-family level; specimen-level generalisation cannot be measured.
* Each condition was imaged in its own session -> acquisition effects are confounded with condition.
* All Controls are 40X (the magnification-only baseline shows magnification alone does not explain performance, but the confound remains).
* Small classes (Hypo 7 images); wide fold-to-fold variation (SD above).
* H1 series condition undocumented -> excluded from training; used only as a technical inference test (no ground truth).
* Local CPU run; SIT HPC was unavailable. Not run locally: dinov2_small/hist_gb, resnet18/hist_gb, efficientnet_b0/hist_gb, mobilenet_v3_large/hist_gb, dinov2_small+handcrafted/hist_gb. On the laptop CPU, HistGradientBoosting took 47-467 s per candidate on the 156 handcrafted features (varying with load) and ran for more than 19 minutes without finishing on the 768-d DINOv2 features. XGBoost covers gradient boosting for every embedding set. Run with --full-grid on HPC (scripts/hpc/nucleus_job.sbatch) to include them.
  The full-grid HPC run is prepared and ready but has **not** been executed: `docs/HPC_NUCLEUS_RUNBOOK.md`, `scripts/hpc/`.

## 19. Model export

`exports/nucleus_final_export.zip` (84.4 MB, SHA-256 `a0e12d57082937c323d5684c37e429605d2228c059e0a2b6e9542679cc84daf0`) and the extracted
`exports/nucleus_final_export/`. Fresh-process import smoke test from the extracted ZIP: PASSED
(max probability difference 4.499999999999296e-07; sample predictions on training images are a
functional check, H1 predictions are a technical test - neither is an accuracy estimate).

## 20. Operating the live application

```
powershell -ExecutionPolicy Bypass -File C:\Users\Adarsh\Projects\cornea\webapp\scripts\start_app.ps1
```

Open http://127.0.0.1:8000, sign in with an account from `webapp\backend\.env` (git-ignored; created by `setup_app.ps1`). Go to **Nucleus Analysis**.

### Demo walkthrough (about 10 minutes)

1. **1 · Overview** - file -> unique -> eligible -> leakage-group counts; severity readiness shows 0 labels (honest blocker).
2. **2 · Gallery** - original images by condition; open one to show SHA-256, magnification, duplicate role, leakage group.
3. **3 · Audit** - H1 25 -> 17 (byte-identical `_MIP` copies), near-duplicate pairs, contact sheets, excluded files.
4. **4 · Augmentation** - transform catalogue, then before/after rows (rotations, flips, jitter); rules: training-only, parent-linked.
5. **5 · Preprocessing** - six-step preview: RGB -> DAPI plane -> stretch -> 512 px -> 224 px -> Otsu mask.
6. **6 · Models** - comparison chart vs baselines, selected model and rule, confusion matrix, per-class table, ablation.
7. **7 · Inference** - upload a Nucleus image (or run the 17 unlabelled H1 images): predicted condition, probabilities, confidence,
   uncertainty, warnings; read out the notice (condition resemblance, not severity, not a diagnosis).
8. **8 · Annotation** - show how an expert assigns Control/Mild/Moderate/Severe and how readiness checks unblock severity training.
9. **9 · Report** - download this report, manifests and metrics.

PAMR remains a separate module (sidebar: "PAMR pilot (separate)"); storage monitoring and alerts are unchanged.
