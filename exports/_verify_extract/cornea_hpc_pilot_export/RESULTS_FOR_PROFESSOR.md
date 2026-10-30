# OP-116 cornea pilot — HPC results (2026-10-26)

**Task evaluated:** predict the *experimental source group* of a PAMR image, i.e. which folder of
`PAMR/Hypo/7 day hypo/{40x,63x}/{h7,hm7,m7}` it came from. This is a three-class
exploratory task. **It is not four-class damage-severity grading** (Control / Mild / Moderate /
Severe). Severity training is still blocked because no verified severity labels exist (section 6).

**Where it ran:** SIT compute node `sit-gpu` (partition `gpu-nodes`), Slurm jobs 3538 (DINOv2 extraction +
nested CV) and 3540 (comparison/export), **CPU only**. The node's NVIDIA stack has a driver/library
mismatch (section 7), so no GPU was used and none was needed.

## 1. Data and protocol

| Item | Value |
|---|---|
| Archive | `drive-download-20261026T090122Z-1-001.zip` (audited; SHA-256 recorded in `model_manifest.json`) |
| Eligible images | 64 PAMR images: h7 = 15, hm7 = 14, m7 = 35 (Nucleus controls and other folders excluded) |
| Grouping | exact/perceptual duplicate clusters; 64 clusters (no duplicates detected). Animal / cornea / field IDs were not supplied |
| Outer CV | 5 grouped, class-balanced folds, seed 42 — **byte-identical split file for all 15 candidates** |
| Inner CV | up to 3 grouped folds inside each outer training fold, for all hyper-parameter selection |
| Fold-local fitting | imputation, scaling, PCA, fusion weight and stacking meta-model are all fitted on training rows only; outer-fold labels are never used for tuning |
| Selection metric | mean outer-fold macro-F1 (pre-declared tie rule below); training accuracy is never used |

**Visual backbone:** `facebook/dinov2-small` at pinned revision `ed25f3a31f01632728cabb09d1542f84ab7b0056`
(Apache-2.0). The weights were verified as follows:
- SHA-256 `ae1e99fc…14be1` matches both the recorded provenance and the Hugging Face LFS etag.
- All 4 files come from the pinned commit.
- All 223 tensors (22.06 M parameters) are finite.
- The model loaded with no missing or mismatched keys.

The backbone is frozen. Each image is represented by the concatenation of the CLS token and the mean
patch token, giving 768 dimensions. All 64 real images were embedded on CPU in 2.2 s with **0 extraction errors**, and a
repeated batch reproduced the embeddings exactly (max |Δ| = 0). The embeddings are cached under a documented
SHA-256 cache key (`embedding_cache_key.json`).

## 2. Model comparison (real results, identical folds)

| Rank | Model | Inputs | Outer macro-F1 mean ± SD | Pooled OOF macro-F1 | Balanced acc. | h7 F1 | hm7 F1 | m7 F1 | Folds better than classical LR |
|---:|---|---|---|---:|---:|---:|---:|---:|:---:|
| 1 | dinov2_rbf_svm | DINOv2 | 0.767 ± 0.075 | 0.769 | 0.756 | 0.87 | 0.55 | 0.89 | 5/5 |
| **2** | **dinov2_linear_svm ★ selected** | DINOv2 | **0.762 ± 0.059** | **0.765** | **0.756** | 0.87 | 0.52 | 0.91 | 5/5 |
| 3 | hybrid_b_oof_probability_fusion | hand + DINOv2 | 0.745 ± 0.045 | 0.758 | 0.760 | 0.79 | 0.58 | 0.90 | 5/5 |
| 4 | hybrid_c_oof_stacking | hand + DINOv2 | 0.737 ± 0.067 | 0.746 | 0.751 | 0.81 | 0.54 | 0.89 | 5/5 |
| 5 | hybrid_a_concat_pca_logistic | hand + DINOv2 | 0.715 ± 0.184 | 0.721 | 0.733 | 0.71 | 0.59 | 0.87 | 4/5 |
| 6 | dinov2_logistic_regression | DINOv2 | 0.694 ± 0.026 | 0.695 | 0.708 | 0.79 | 0.44 | 0.85 | 5/5 |
| 7 | logistic_regression (classical choice) | handcrafted | 0.610 ± 0.059 | 0.621 | 0.644 | 0.59 | 0.57 | 0.70 | — |
| 8 | extra_trees | handcrafted | 0.604 ± 0.161 | 0.622 | 0.611 | 0.57 | 0.54 | 0.76 | 2/5 |
| 9 | numpy_logistic | handcrafted | 0.574 ± 0.136 | 0.600 | 0.603 | 0.62 | 0.46 | 0.71 | 1/5 |
| 10 | numpy_rbf_kernel_ridge | handcrafted | 0.568 ± 0.074 | 0.591 | 0.595 | 0.53 | 0.54 | 0.71 | 2/5 |
| 11 | random_forest | handcrafted | 0.542 ± 0.070 | 0.574 | 0.586 | 0.51 | 0.50 | 0.71 | 1/5 |
| 12 | rbf_svm | handcrafted | 0.538 ± 0.167 | 0.574 | 0.570 | 0.48 | 0.52 | 0.72 | 2/5 |
| 13 | linear_svm | handcrafted | 0.526 ± 0.112 | 0.563 | 0.587 | 0.58 | 0.44 | 0.67 | 0/5 |
| 14 | hist_gradient_boosting | handcrafted | 0.507 ± 0.100 | 0.533 | 0.530 | 0.52 | 0.36 | 0.72 | 0/5 |
| 15 | majority_baseline | — | 0.236 ± 0.005 | 0.236 | 0.333 | 0.00 | 0.00 | 0.71 | 0/5 |

The classical rows (7–15) are the completed benchmark run `pamr_group_pilot_20261026T105659Z_83b5f61b`. They were
reused, not recomputed. Full metrics (accuracy, MCC, macro one-vs-rest ROC-AUC, log-loss, Brier, per-class
precision/recall/specificity) are in `model_comparison_all.csv/json` and `per_class_metrics_all.csv`. Plots are in
`model_comparison_all.png` and `confusion_matrices.png`.

**Pooled out-of-fold confusion matrices** (rows = true, columns = predicted; order h7, hm7, m7):

| Model | h7 row | hm7 row | m7 row |
|---|---|---|---|
| dinov2_linear_svm (selected) | 13 · 2 · 0 | 2 · 6 · 6 | 0 · 1 · 34 |
| dinov2_rbf_svm | 13 · 1 · 1 | 2 · 6 · 6 | 0 · 1 · 34 |
| hybrid_b_oof_probability_fusion | 13 · 2 · 0 | 3 · 7 · 4 | 2 · 1 · 32 |
| logistic_regression (classical) | 11 · 2 · 2 | 2 · 8 · 4 | 9 · 4 · 22 |

## 3. Selected model and why

The rule was declared in `compare_and_export.py` before the DINOv2 results were inspected:
1. Exclude candidates with any outer-fold error, and exclude the majority baseline.
2. Rank by mean outer-fold macro-F1.
3. Treat candidates within 0.01 of the best as tied.
4. Break ties by lower fold SD, then by higher pooled OOF macro-F1, then by simpler inputs.

`dinov2_rbf_svm` (0.767) and `dinov2_linear_svm` (0.762) are tied, and the linear SVM has the lower fold SD
(0.059 vs 0.075). **Selected: `dinov2_linear_svm`**. It is a frozen DINOv2-small embedding, followed by median
imputation and standardisation, then a linear SVM (class-balanced, C = 0.01, no PCA). C = 0.01 was chosen by inner CV in
4 of 5 outer folds and is used for the final fit on all 64 images.

Interpretation:
- Frozen DINOv2 features beat the best handcrafted model by about +0.15 macro-F1 on every one of the 5 folds.
- The hybrids did **not** improve on DINOv2-only features. Hybrid B has the lowest SD of the top group (0.045) and the
  best hm7 F1, but its mean is 0.017–0.022 lower.
- Differences within the top four (0.737–0.767) are smaller than the fold-to-fold spread and should not be treated as
  real differences with n = 64.
- **hm7 is the weak class.** Recall is 6/14 for the selected model; hm7 is mostly confused with m7.

## 4. Exported model

`cornea_hpc_pilot_export.zip` contains a self-contained bundle (selected model, class map, preprocessing, pinned DINOv2
checkpoint, code, requirements, configuration, manifests, split assignments, OOF predictions for every candidate,
metrics, inference script, `SHA256SUMS.txt`). Run `python predict.py --input <image|dir> --output preds.csv`;
`python predict.py --self-test` re-checks 6 bundled images.

The self-test images are training images. The self-test checks reproducibility of loading and prediction, not accuracy.

Tests performed:
- the 14 project unit tests passed on sit-gpu;
- the classical candidate validation passed (9/9 candidates × 5 folds);
- the checkpoint verification passed;
- the outer folds were confirmed identical across runs;
- the fresh-process (`python -I`) bundle self-test passed on sit-gpu (max |Δp| = 0);
- the local fresh-process test after download is recorded in `LOCAL_VERIFICATION.md`.

## 5. Limitations (please read before quoting numbers)

- **Source group ≠ severity.** The model separates the h7/hm7/m7 experimental groups. It says nothing about damage
  grade.
- **Small sample, no biological grouping.** There are 64 images, and animal, cornea and field IDs are absent, so images
  from the same cornea may fall in both training and test folds. The CV estimates are therefore likely optimistic. A
  frozen general-purpose backbone can also pick up acquisition or session signatures as well as biology.
- **Partial acquisition confound.** The 63x share differs by group (h7 10/15, hm7 7/14, m7 26/35). One h7 image is
  2082×1410 (all others are 1024×1024), and one m7 image is a GIF (first frame used).
- **No independent test set.** All numbers are cross-validated estimates on one archive.
- **Probabilities are uncalibrated.** SVC probabilities come from scikit-learn's internal Platt scaling.
  `SVC(probability=True)` is deprecated in scikit-learn 1.9 and is scheduled for removal in 1.11, so the bundle pins
  scikit-learn 1.9.1.
- Hybrid B/C fusion weights and meta-models were chosen inside each training fold, but the per-fold fusion weight value
  was not logged (only the branch hyper-parameters were).

## 6. Severity-label audit (final)

The audit searched three places:
- `manifests/severity_labels_template.csv`: 75 rows (64 PAMR, 11 Nucleus). `severity_label`, `annotator`,
  `animal_id`, `cornea_id` and `field_id` are empty in all 75 rows.
- The workspace: no other annotation file (CSV/XLSX/TSV/JSON/TXT/DOCX) exists.
- The archive: it contains only images and nested archives, and its `PAMR/Control/` directory is empty.

The separate `E:\cornea\PAMR\PAMR control` folder contains candidate control images. These images carry no expert label
and give no Mild/Moderate/Severe examples.

**Severity-model training is blocked by missing ground-truth labels.** The h7/hm7/m7 labels were not substituted. Next
step: experts fill the template (one of Control/Mild/Moderate/Severe per image, plus animal, cornea and field IDs), then
run `scripts/train_severity.py`.

## 7. Separate HPC issue — GPU unavailable (needs the cluster administrator)

On `sit-gpu`, running `nvidia-smi` returns `Failed to initialize NVML: Driver/library version mismatch`. The loaded
kernel module is **580.173.02**, while the user-space NVML library is **580.178**. CUDA is unusable until an
administrator aligns them, usually by rebooting into the matching kernel module or reinstalling a matching driver. No
driver, CUDA or system configuration was changed by this campaign. Details are in `HPC_GPU_ISSUE.md`.
