| # | Model | Family | Macro-F1 (mean ± SD) | Accuracy | QWK | MAE (grades) | Macro-F1 95% CI | Real images → C / Mi / Mo / S | Outer folds |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `finetune_vit_s_dinov2__ce__lr2e-5_e20` | fine-tuned network (post-hoc follow-up †) | **0.992** ± 0.007 | 0.992 | 0.997 | 0.008 | 0.983–0.998 | 76 / 1 / 0 / 0 | 5×3 |
| 2 | `finetune_convnext_tiny__corn` | fine-tuned network | **0.988** ± 0.008 | 0.988 | 0.995 | 0.012 | 0.979–0.995 | 77 / 0 / 0 / 0 | 5×3 |
| 3 | `finetune_convnext_small__corn` | fine-tuned network (post-hoc follow-up †) | **0.987** ± 0.010 | 0.987 | 0.995 | 0.013 | 0.972–0.998 | 77 / 0 / 0 / 0 | 5×3 |
| 4 | `finetune_convnext_tiny__ce` | fine-tuned network | **0.979** ± 0.011 | 0.979 | 0.992 | 0.021 | 0.978–0.993 | 77 / 0 / 0 / 0 | 5×3 |
| 5 | `dinov2_l+morph_logreg` | frozen foundation model | **0.966** ± 0.019 | 0.968 | 0.987 | 0.032 | 0.953–0.982 | 76 / 1 / 0 / 0 | 5×3 |
| 6 | `dinov2_l+morph_ordinal_logreg` | frozen foundation model | **0.966** ± 0.014 | 0.964 | 0.986 | 0.036 | 0.949–0.979 | 77 / 0 / 0 / 0 | 5×3 |
| 7 | `dinov2_b+morph_logreg` | frozen foundation model | **0.963** ± 0.020 | 0.963 | 0.982 | 0.040 | 0.942–0.980 | 77 / 0 / 0 / 0 | 5×3 |
| 8 | `dinov2_s_logreg` | frozen foundation model | **0.961** ± 0.016 | 0.962 | 0.976 | 0.045 | 0.939–0.979 | 77 / 0 / 0 / 0 | 5×3 |
| 9 | `dinov2_l_logreg` | frozen foundation model | **0.960** ± 0.019 | 0.961 | 0.983 | 0.040 | 0.942–0.978 | 76 / 1 / 0 / 0 | 5×3 |
| 10 | `dinov2_b_logreg` | frozen foundation model | **0.959** ± 0.018 | 0.957 | 0.980 | 0.045 | 0.935–0.976 | 77 / 0 / 0 / 0 | 5×3 |
| 11 | `finetune_vit_s_dinov2__ce` | fine-tuned network | **0.883** ± 0.157 | 0.881 | 0.927 | 0.138 | 0.835–0.922 | 71 / 5 / 1 / 0 | 5×1 |
| 12 | `morph_svm_rbf` | handcrafted morphometrics | **0.844** ± 0.036 | 0.852 | 0.925 | 0.160 | 0.811–0.889 | 65 / 5 / 2 / 5 | 5×3 |
| 13 | `morph_hist_gbm` | handcrafted morphometrics | **0.829** ± 0.035 | 0.829 | 0.905 | 0.190 | 0.786–0.868 | 60 / 13 / 4 / 0 | 5×3 |
| 14 | `morph_logreg` | handcrafted morphometrics | **0.827** ± 0.032 | 0.839 | 0.919 | 0.175 | 0.797–0.874 | 70 / 4 / 3 / 0 | 5×3 |
| 15 | `morph_ordinal_logreg` | handcrafted morphometrics | **0.823** ± 0.031 | 0.828 | 0.914 | 0.187 | 0.787–0.864 | 67 / 7 / 3 / 0 | 5×3 |
| 16 | `finetune_efficientnet_b0__corn__lr1e-3_e25` | fine-tuned network (post-hoc follow-up †) | **0.821** ± 0.138 | 0.823 | 0.817 | 0.261 | 0.775–0.870 | 75 / 2 / 0 / 0 | 5×1 |
| 17 | `morph_extra_trees` | handcrafted morphometrics | **0.819** ± 0.047 | 0.820 | 0.902 | 0.199 | 0.774–0.862 | 57 / 16 / 4 / 0 | 5×3 |
| 18 | `finetune_vit_s_dinov2__corn` | fine-tuned network | **0.812** ± 0.096 | 0.813 | 0.923 | 0.189 | 0.764–0.858 | 67 / 10 / 0 / 0 | 5×1 |
| 19 | `morph_random_forest` | handcrafted morphometrics | **0.807** ± 0.054 | 0.810 | 0.892 | 0.213 | 0.765–0.852 | 58 / 16 / 3 / 0 | 5×3 |
| 20 | `finetune_efficientnet_b0__ce__lr1e-3_e25` | fine-tuned network (post-hoc follow-up †) | **0.768** ± 0.151 | 0.769 | 0.731 | 0.365 | 0.711–0.827 | 72 / 3 / 2 / 0 | 5×1 |
| 21 | `finetune_efficientnet_b0__corn` | fine-tuned network | **0.524** ± 0.118 | 0.532 | 0.450 | 0.735 | 0.464–0.596 | 53 / 17 / 6 / 1 | 5×1 |
| 22 | `finetune_efficientnet_b0__ce` | fine-tuned network | **0.485** ± 0.071 | 0.495 | 0.431 | 0.775 | 0.442–0.542 | 48 / 13 / 8 / 8 | 5×1 |
| 23 | `rule_provisional_grader` | rule (no training) | **0.257** ± 0.000 | 0.321 | 0.575 | 0.835 | 0.227–0.289 | 72 / 5 / 0 / 0 | — |
