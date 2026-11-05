# Nucleus model comparison - experimental-condition pilot

> Exploratory experimental-condition pilot (Control / Hypo / Hypo+Met / Met, 7-day series). It predicts resemblance to an experimental condition group. It is NOT a damage-severity grade, not validated across independent corneas, and not a clinical assessment.

* Data: 60 unique originals (Control 11, Hypo 7, Hypo+Met 14, Met 28), 56 leakage groups.
* Validation: StratifiedGroupKFold(5) x 3 repeats (seeds [42, 43, 44]); inner StratifiedGroupKFold(3) for hyper-parameters. leakage groups = exact-duplicate + near-duplicate (same-field) families; specimen/cornea IDs are not recorded. standard8 views of outer-train images only; validation uses untouched originals.
* Primary metric: mean outer-fold macro-F1 (SD over the 15 outer folds). Tie margin 0.01, resolved by pre-declared simplicity.
* Run: `runs/nucleus_condition_20261105T110625Z` (all OOF predictions, fold assignments, per-class metrics and selected params per fold are saved there).

## All candidates (augmentation policy standard8) and baselines

| features | classifier | policy | macro-F1 (mean +- SD) | balanced acc. | pooled OOF macro-F1 | pooled MCC |
|---|---|---|---|---|---|---|
| dinov2_small+handcrafted | linear_svm | standard8 | 0.683 +- 0.190 | 0.707 | 0.697 | 0.663 |
| dinov2_small+handcrafted | logreg | standard8 | 0.676 +- 0.216 | 0.703 | 0.686 | 0.646 |
| resnet18 | rbf_svm | standard8 | 0.592 +- 0.141 | 0.614 | 0.605 | 0.549 |
| efficientnet_b0 | linear_svm | standard8 | 0.578 +- 0.125 | 0.600 | 0.590 | 0.534 |
| resnet18 | linear_svm | standard8 | 0.575 +- 0.134 | 0.600 | 0.587 | 0.511 |
| efficientnet_b0 | logreg | standard8 | 0.566 +- 0.122 | 0.588 | 0.574 | 0.501 |
| dinov2_small | logreg | standard8 | 0.566 +- 0.171 | 0.602 | 0.584 | 0.510 |
| resnet18 | logreg | standard8 | 0.548 +- 0.140 | 0.567 | 0.563 | 0.470 |
| resnet18 | random_forest | standard8 | 0.544 +- 0.131 | 0.578 | 0.562 | 0.502 |
| efficientnet_b0 | rbf_svm | standard8 | 0.532 +- 0.108 | 0.554 | 0.542 | 0.528 |
| efficientnet_b0 | random_forest | standard8 | 0.532 +- 0.093 | 0.555 | 0.535 | 0.487 |
| efficientnet_b0 | xgboost | standard8 | 0.528 +- 0.103 | 0.548 | 0.541 | 0.487 |
| mobilenet_v3_large | logreg | standard8 | 0.527 +- 0.094 | 0.559 | 0.538 | 0.466 |
| dinov2_small+handcrafted | rbf_svm | standard8 | 0.523 +- 0.109 | 0.553 | 0.538 | 0.510 |
| resnet18 | xgboost | standard8 | 0.522 +- 0.087 | 0.556 | 0.531 | 0.494 |
| mobilenet_v3_large | linear_svm | standard8 | 0.521 +- 0.124 | 0.539 | 0.534 | 0.436 |
| dinov2_small | linear_svm | standard8 | 0.508 +- 0.100 | 0.547 | 0.519 | 0.483 |
| resnet18 | extra_trees | standard8 | 0.498 +- 0.087 | 0.543 | 0.506 | 0.505 |
| dinov2_small+handcrafted | xgboost | standard8 | 0.496 +- 0.097 | 0.523 | 0.512 | 0.468 |
| handcrafted | linear_svm | standard8 | 0.496 +- 0.144 | 0.528 | 0.518 | 0.433 |
| mobilenet_v3_large | xgboost | standard8 | 0.492 +- 0.115 | 0.507 | 0.520 | 0.446 |
| dinov2_small | rbf_svm | standard8 | 0.488 +- 0.122 | 0.517 | 0.506 | 0.467 |
| handcrafted | logreg | standard8 | 0.487 +- 0.155 | 0.532 | 0.516 | 0.391 |
| dinov2_small+handcrafted | random_forest | standard8 | 0.483 +- 0.109 | 0.506 | 0.504 | 0.447 |
| handcrafted | random_forest | standard8 | 0.480 +- 0.148 | 0.496 | 0.505 | 0.406 |
| dinov2_small | xgboost | standard8 | 0.472 +- 0.100 | 0.503 | 0.473 | 0.418 |
| mobilenet_v3_large | rbf_svm | standard8 | 0.464 +- 0.108 | 0.488 | 0.476 | 0.418 |
| efficientnet_b0 | extra_trees | standard8 | 0.458 +- 0.079 | 0.505 | 0.464 | 0.464 |
| dinov2_small+handcrafted | extra_trees | standard8 | 0.456 +- 0.078 | 0.474 | 0.473 | 0.414 |
| handcrafted | rbf_svm | standard8 | 0.455 +- 0.127 | 0.483 | 0.473 | 0.355 |
| handcrafted | extra_trees | standard8 | 0.453 +- 0.126 | 0.470 | 0.466 | 0.384 |
| handcrafted | hist_gb | standard8 | 0.449 +- 0.112 | 0.454 | 0.459 | 0.335 |
| dinov2_small | random_forest | standard8 | 0.446 +- 0.113 | 0.485 | 0.455 | 0.398 |
| handcrafted | xgboost | standard8 | 0.439 +- 0.142 | 0.462 | 0.464 | 0.376 |
| dinov2_small | extra_trees | standard8 | 0.437 +- 0.103 | 0.484 | 0.458 | 0.432 |
| mobilenet_v3_large | random_forest | standard8 | 0.420 +- 0.082 | 0.446 | 0.437 | 0.336 |
| mobilenet_v3_large | extra_trees | standard8 | 0.387 +- 0.121 | 0.427 | 0.407 | 0.353 |
| magnification | magnification_only | none | 0.221 +- 0.042 | 0.467 | 0.218 | 0.233 |
| handcrafted | majority | none | 0.159 +- 0.010 | 0.250 | 0.159 | 0.000 |

## Selected

**dinov2_small+handcrafted + logreg** (final params `{"C": 0.1}`).
highest mean outer-fold macro-F1 (0.683); 2 candidate(s) within 0.01 resolved by pre-declared complexity order (simpler model/feature set preferred). Candidates within the margin: dinov2_small+handcrafted/logreg (0.676), dinov2_small+handcrafted/linear_svm (0.683).

Not evaluated: fine-tuned CNNs (CPU only and 60 originals - frozen encoders are the defensible choice), ConvNeXt-Tiny,
microscopy-specific foundation models (none available locally), ordinal models (conditions are nominal; the ordinal code path is ready
for severity labels).
