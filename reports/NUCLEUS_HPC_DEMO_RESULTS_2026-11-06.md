# Nucleus HPC demo results — 2026-11-06 (SIT HPC)

> **Four-class severity classification is blocked pending expert annotations. The completed HPC experiment is an
> experimental-condition pilot, not a severity classifier.**
>
> **Task trained: Condition task — Control / Hypo / Hypo+Met / Met** (nominal experimental groups from the documented
> folders). It is **not** Control / Mild / Moderate / Severe and must never be presented as a damage grade.

All numbers below are read from the HPC artifacts in `runs_hpc/` (downloaded archive verified by SHA-256).

## 1. Provenance

| Item | Value |
|---|---|
| Branch | `feature/nucleus-severity-readiness` |
| Commit used for training (stages 01-05) | `0f39aff` (bundle SHA-256 `a82f37c2…643f`) |
| Commit used for comparison/export (stages 07-09) | `c2c2b19`: differs from `0f39aff` only in stage 09 export-version naming and runbook text (bundle SHA-256 `7d5e8064…23acc`) |
| Expert severity labels | **None returned** (0 / 81 graded; no workbook in `datasets/Nucleus/annotations/returned/`) |
| Severity gate | **BLOCKED — VERIFIED FOUR-CLASS SEVERITY LABELS NOT AVAILABLE** (stage 01 with `task: severity` → exit 2) |
| Cluster | login `sitgpumaster` (192.168.192.11); compute `sit-gpu`, partition `gpu-nodes`; cluster idle at start, no other users' jobs |
| GPU | **2 × NVIDIA L40, 44.6 GB** each; torch 2.14.1+cu130, cuDNN 9.24 |
| GPU preflight | **PREFLIGHT OK / GPU PREFLIGHT OK** (job 3889). CUDA matmul OK. **NVML fault:** `nvidia-smi` → *Driver/library version mismatch* (kernel module 580.173.02, NVML library 580.178.04). CUDA compute is unaffected; monitoring is broken. Report to SIT admins; no driver changes were made |
| Data checksums | image manifest `fb1b0f63…f72d`, labels file `25d81cd1…ab4a`; 89/89 primary files verified, 0 missing, 0 mismatched |

## 2. Slurm jobs

`sacct` is disabled on this cluster. States come from `squeue`, logs (`hpc/nucleus/logs/`) and stage markers (`runs_hpc/stages/`).

| Stage | Job ID | Status | Exit | Output | Issue |
|---|---|---|---|---|---|
| GPU preflight | 3887 | failed (by design) | 3 | log | treated `nvidia-smi` failure as fatal; script fixed to gate on CUDA |
| GPU preflight | 3889 | **completed** | 0 | `PREFLIGHT OK`, `GPU PREFLIGHT OK` | NVML warning only |
| 01 validation (condition) | 3890 | failed (correctly) | 1 | `bundle checksum FAILED` | a file was edited after unzip → rebuilt and re-uploaded bundle |
| benchmark / fine-tune | 3891, 3892 | cancelled (own jobs) | — | — | dependency never satisfiable after 3890 |
| 01 validation (condition) | 3893 | **completed** | 0 | `DATASET OK`, 60 originals, 0 fold leaks, recommended folds 5 | — |
| benchmark / fine-tune | 3894, 3895 | cancelled (own jobs) | — | — | stuck `InvalidAccount` after a dependency; resubmitted without one |
| 02-04 features, classical grid, DINOv2 | 3897 | **completed** | 0 | `runs_hpc/nucleus_condition_20261106T033329Z/` (412 s) | — |
| 05 fine-tune array 0-3 | 3898_0..3 | **completed** | 0 | `runs_hpc/nucleus_condition_ft_<arch>__ce_cv/` | — |
| 06 ordinal | not submitted | — | — | — | severity only; not valid for the nominal condition task |
| 07-09 compare, final, export | 3902 | **completed** | 0 | `runs_hpc/comparison/`, `runs_hpc/export/` | — |
| 10 collect | interactive | completed | 0 | `nucleus_hpc_outputs_condition_20261106T034645Z.tar.gz` (SHA-256 `ea6430e1…5366`) | a first collect without `CORNEA_TASK` was mis-named `…severity…`; deleted and re-collected |

Stage markers: `00-05 (×4), 07, 08, 09` all `.done`; no `.failed`.

## 3. Evaluation design (as executed)

StratifiedGroupKFold(5) × 3 seeds (42, 43, 44) over duplicate/near-duplicate families (56 groups; Control 10, Hypo 6,
Hypo+Met 13, Met 27). Inner group CV for hyperparameters; augmentation of outer-training originals only; validation on
untouched originals. Identical outer folds for classical and fine-tuned runs (stage 07 verified). **No independent test
set exists**, so the metrics below are out-of-fold cross-validation estimates, not test results. Groups are image
families, **not corneas** (cornea IDs are not recorded; 1-3 corneas per condition).

## 4. Model comparison (outer-fold macro-F1, mean ± SD over 15 folds)

| Family | Best configuration | Macro-F1 | Balanced acc. | MCC |
|---|---|---|---|---|
| **Frozen DINOv2-small + handcrafted, LogReg (selected)** | standard8 aug | **0.676 ± 0.216** | 0.703 | 0.646 |
| Frozen DINOv2-small + handcrafted, linear SVM | standard8 | 0.683 ± 0.190 | 0.707 | 0.663 |
| Frozen ResNet18 embeddings, RBF SVM | standard8 | 0.592 ± 0.141 | 0.614 | 0.549 |
| Frozen EfficientNet-B0 embeddings, linear SVM | standard8 | 0.578 ± 0.125 | 0.600 | 0.534 |
| Frozen DINOv2-small alone, LogReg | standard8 | 0.566 ± 0.171 | 0.602 | 0.510 |
| Frozen MobileNetV3 embeddings, LogReg | standard8 | 0.527 ± 0.094 | 0.559 | 0.466 |
| Handcrafted only, linear SVM | standard8 | 0.496 ± 0.144 | 0.528 | 0.433 |
| Fine-tuned ConvNeXt-Tiny (CE) | online aug | 0.482 ± 0.156 | 0.535 | 0.497 |
| Fine-tuned ResNet18 (CE) | online aug | 0.370 ± 0.162 | 0.410 | 0.297 |
| Fine-tuned EfficientNet-B0 (CE) | online aug | 0.341 ± 0.119 | 0.407 | 0.189 |
| Fine-tuned MobileNetV3-Large (CE) | online aug | 0.282 ± 0.125 | 0.374 | 0.180 |
| Baseline: magnification only | — | 0.221 ± 0.042 | 0.467 | 0.233 |
| Baseline: majority class | — | 0.159 ± 0.010 | 0.250 | 0.000 |

Full table (54 candidates): `runs_hpc/comparison/comparison.md`.

**Selection (pre-registered rule):** the highest mean was the linear SVM (0.683). The logistic model (0.676) lies within the
0.01 tie margin and is simpler, so it was selected. Fine-tuned CNNs were clearly worse than frozen features: with
about 60 images, full fine-tuning over-fits, as the protocol anticipated.

**Augmentation ablation (selected feature set + LogReg):** none 0.610, dihedral4 0.652, standard8 0.676.

**Group-level bootstrap (2,000 resamples of image families), selected model:** macro-F1 0.686 (95% CI 0.564-0.788);
balanced accuracy 0.690 (95% CI 0.589-0.807). Fine-tuned: ConvNeXt-T 0.498 [0.414, 0.568], ResNet18 0.387 [0.314, 0.438],
EfficientNet-B0 0.371 [0.267, 0.448], MobileNetV3 0.329 [0.251, 0.408] (1,000 resamples).

## 5. Selected model: per-class results (out-of-fold, pooled over 3 seeds)

| Class | Precision | Recall | F1 | Originals |
|---|---|---|---|---|
| Control | 0.816 | 0.939 | 0.873 | 11 |
| Hypo | 0.500 | **0.333** | 0.400 | 7 |
| Hypo+Met | 0.650 | 0.619 | 0.634 | 14 |
| Met | 0.830 | 0.869 | 0.849 | 28 |

Confusion matrix (rows = true, columns = predicted; summed over 3 seeds; order Control, Hypo, Hypo+Met, Met):

```
Control   [31  0  1  1]
Hypo      [ 0  7  8  6]
Hypo+Met  [ 4  4 26  8]
Met       [ 3  3  5 73]
```

Accuracy by magnification (OOF): 40X 0.821 (84 predictions), 63X 0.708 (96 predictions). Image: `runs_hpc/nucleus_condition_20261106T033329Z/confusion_matrix_oof.png`.

## 6. Export and inference

| Item | Value |
|---|---|
| Bundle | `exports/nucleus_final_export/` (copied from `runs_hpc/export/`), zip `exports/nucleus_final_export.zip` |
| Zip SHA-256 | `552b463a01cd2381bb9d8e949683f9032ea4356b05b39dce2c6303cae0c31d7e` (verified on SIT and on the laptop) |
| Manifest | `model_version: nucleus-condition-pilot-2.0.0-hpc`, **`task_id: condition`**, `ordinal: false`, `model_kind: sklearn_pipeline`, `feature_set: dinov2_small+handcrafted` |
| **Classes predicted** | **Control, Hypo, Hypo+Met, Met** |
| HPC smoke test | fresh isolated process: labels match, max probability diff 4.9e-7, passed |
| Laptop inference (`predict.py`, isolated) | 4/4 labels match the HPC-recorded predictions; max probability diff 5.1e-7; probabilities sum to 1. Output: `runs/local_inference_check.csv` |
| Previous laptop-trained pilot | preserved as `exports/nucleus_condition_pilot_export_v1_local/` (+ zip) |

The 4 sample images are training images, so their ~0.998 confidences are in-sample and say nothing about accuracy. The
final model scores 1.0 on its own training data (`training_performance`); this is not a generalisation estimate.

## 7. CorneaScope verification (throwaway instance, generated test accounts, real data untouched)

`webapp/backend/tests/verify_installed_nucleus_bundle.py` → **INSTALLED BUNDLE VERIFIED**:
- the model loads as `task_id: condition`, `severity_available: false`;
- single-image and batch Nucleus prediction return 200, and probabilities sum to 1;
- the severity endpoint returns **409**: "Four-class Nucleus severity prediction is unavailable: no expert-verified severity labels…";
- the pipeline panel shows: audit done, augmentation done, **expert severity labels blocked**, HPC package done,
  **HPC outputs returned done**, severity model pending;
- storage monitoring (`/api/units`, `/api/dashboard`) is unaffected.

## 8. What this result does and does not support

**Supports:** the full Nucleus pipeline (validation gate → features → classical and deep comparison → selection → export →
inference → app) runs end to end on SIT GPUs with checksums and provenance. Frozen DINOv2+texture features separate the
four *experimental conditions* far above the magnification-only and majority baselines.

**Does not support:**
- any statement about damage **severity** (no expert grades exist);
- generalisation to new **corneas**: groups are image families, each condition was imaged in one session from 1-3
  corneas, so condition is confounded with session, staining and objective (all Controls are 40X);
- a held-out test score: none exists;
- reliable recognition of **Hypo** (recall 0.33; 7 images, 6 groups).

## 9. Limitations for today's demo
1. Severity: blocked until Mam returns grades (annotation pack ready; one import command).
2. Condition pilot only; the classes are experimental groups, not grades.
3. Cross-validation over image families, not corneas; wide uncertainty (fold SD ±0.22; CI 0.56-0.79).
4. NVML/driver mismatch on `sit-gpu` (monitoring only) should be fixed by SIT admins.
5. Fine-tuned CNNs under-performed; that is consistent with the small-data design, not a pipeline fault.
