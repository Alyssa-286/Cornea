# Nucleus model comparison (condition)

Selected: **dinov2_small+handcrafted/logreg** (classical) - highest mean outer-fold macro-F1 (0.683); 2 candidate(s) within 0.01 resolved by pre-declared complexity (simpler preferred).

| family | candidate | macro-F1 (mean ± sd) | balanced acc | MCC | QWK | ordinal MAE |
|---|---|---|---|---|---|---|
| classical | dinov2_small+handcrafted/linear_svm | 0.683 ± 0.190 | 0.707 | 0.663 | - | - |
| classical | dinov2_small+handcrafted/logreg | 0.676 ± 0.216 | 0.703 | 0.646 | - | - |
| classical | dinov2_small+handcrafted/logreg | 0.652 ± 0.227 | 0.675 | 0.588 | - | - |
| classical | dinov2_small+handcrafted/linear_svm | 0.636 ± 0.214 | 0.650 | 0.565 | - | - |
| classical | dinov2_small+handcrafted/logreg | 0.610 ± 0.165 | 0.643 | 0.587 | - | - |
| classical | resnet18/rbf_svm | 0.592 ± 0.141 | 0.614 | 0.549 | - | - |
| classical | resnet18/linear_svm | 0.579 ± 0.142 | 0.603 | 0.519 | - | - |
| classical | efficientnet_b0/linear_svm | 0.578 ± 0.125 | 0.600 | 0.534 | - | - |
| classical | dinov2_small/logreg | 0.566 ± 0.171 | 0.602 | 0.510 | - | - |
| classical | resnet18/rbf_svm | 0.564 ± 0.110 | 0.581 | 0.504 | - | - |
| classical | efficientnet_b0/logreg | 0.564 ± 0.118 | 0.585 | 0.493 | - | - |
| classical | resnet18/hist_gb | 0.551 ± 0.128 | 0.572 | 0.490 | - | - |
| classical | resnet18/logreg | 0.549 ± 0.138 | 0.567 | 0.472 | - | - |
| classical | efficientnet_b0/xgboost | 0.544 ± 0.119 | 0.561 | 0.479 | - | - |
| classical | resnet18/random_forest | 0.543 ± 0.137 | 0.575 | 0.493 | - | - |
| classical | dinov2_small+handcrafted/linear_svm | 0.542 ± 0.157 | 0.556 | 0.498 | - | - |
| classical | efficientnet_b0/rbf_svm | 0.532 ± 0.108 | 0.554 | 0.528 | - | - |
| classical | efficientnet_b0/random_forest | 0.529 ± 0.103 | 0.551 | 0.480 | - | - |
| classical | mobilenet_v3_large/logreg | 0.527 ± 0.094 | 0.559 | 0.466 | - | - |
| classical | resnet18/xgboost | 0.525 ± 0.096 | 0.553 | 0.478 | - | - |
| classical | efficientnet_b0/hist_gb | 0.523 ± 0.127 | 0.538 | 0.426 | - | - |
| classical | dinov2_small+handcrafted/rbf_svm | 0.523 ± 0.109 | 0.553 | 0.510 | - | - |
| classical | mobilenet_v3_large/linear_svm | 0.521 ± 0.124 | 0.539 | 0.436 | - | - |
| classical | dinov2_small/linear_svm | 0.508 ± 0.100 | 0.547 | 0.483 | - | - |
| classical | resnet18/extra_trees | 0.506 ± 0.076 | 0.546 | 0.514 | - | - |
| classical | efficientnet_b0/extra_trees | 0.502 ± 0.096 | 0.535 | 0.499 | - | - |
| classical | mobilenet_v3_large/xgboost | 0.501 ± 0.123 | 0.513 | 0.446 | - | - |
| classical | dinov2_small+handcrafted/hist_gb | 0.501 ± 0.138 | 0.526 | 0.457 | - | - |
| classical | handcrafted/linear_svm | 0.496 ± 0.144 | 0.528 | 0.433 | - | - |
| classical | resnet18/rbf_svm | 0.494 ± 0.111 | 0.521 | 0.498 | - | - |
| classical | dinov2_small+handcrafted/xgboost | 0.491 ± 0.119 | 0.521 | 0.476 | - | - |
| classical | dinov2_small/hist_gb | 0.490 ± 0.093 | 0.519 | 0.428 | - | - |
| classical | dinov2_small/rbf_svm | 0.488 ± 0.122 | 0.517 | 0.467 | - | - |
| classical | handcrafted/logreg | 0.487 ± 0.155 | 0.532 | 0.391 | - | - |
| classical | handcrafted/xgboost | 0.483 ± 0.144 | 0.504 | 0.417 | - | - |
| deep_learning | finetune:convnext_tiny/ce | 0.482 ± 0.156 | 0.535 | 0.497 | - | - |
| classical | handcrafted/random_forest | 0.480 ± 0.148 | 0.496 | 0.406 | - | - |
| classical | dinov2_small+handcrafted/random_forest | 0.480 ± 0.106 | 0.503 | 0.439 | - | - |
| classical | mobilenet_v3_large/hist_gb | 0.479 ± 0.129 | 0.497 | 0.394 | - | - |
| classical | mobilenet_v3_large/rbf_svm | 0.464 ± 0.108 | 0.488 | 0.418 | - | - |
| classical | dinov2_small/xgboost | 0.462 ± 0.100 | 0.497 | 0.417 | - | - |
| classical | mobilenet_v3_large/random_forest | 0.455 ± 0.102 | 0.487 | 0.384 | - | - |
| classical | handcrafted/rbf_svm | 0.455 ± 0.127 | 0.483 | 0.355 | - | - |
| classical | dinov2_small+handcrafted/extra_trees | 0.454 ± 0.077 | 0.471 | 0.405 | - | - |
| classical | handcrafted/extra_trees | 0.453 ± 0.126 | 0.470 | 0.384 | - | - |
| classical | dinov2_small/extra_trees | 0.449 ± 0.106 | 0.489 | 0.442 | - | - |
| classical | dinov2_small/random_forest | 0.445 ± 0.114 | 0.482 | 0.390 | - | - |
| classical | handcrafted/hist_gb | 0.444 ± 0.109 | 0.448 | 0.326 | - | - |
| classical | mobilenet_v3_large/extra_trees | 0.392 ± 0.116 | 0.433 | 0.364 | - | - |
| deep_learning | finetune:resnet18/ce | 0.370 ± 0.162 | 0.410 | 0.297 | - | - |
| deep_learning | finetune:efficientnet_b0/ce | 0.341 ± 0.119 | 0.407 | 0.189 | - | - |
| deep_learning | finetune:mobilenet_v3_large/ce | 0.282 ± 0.125 | 0.374 | 0.180 | - | - |
| baseline | magnification/magnification_only | 0.221 ± 0.042 | 0.467 | 0.233 | - | - |
| baseline | handcrafted/majority | 0.159 ± 0.010 | 0.250 | 0.000 | - | - |
