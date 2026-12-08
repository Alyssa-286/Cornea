| Model | Features | Macro-F1 (fold mean ± SD) | Accuracy | Bal. acc. | QWK | MAE | Macro-F1 95% CI | Real images called Control |
|---|---|---|---|---|---|---|---|---|
| dinov2_l+morph_logreg | dinov2_l+morph | 0.966 ± 0.019 | 0.968 | 0.968 | 0.987 | 0.032 | 0.953–0.982 | 0.99 |
| dinov2_l+morph_ordinal_logreg | dinov2_l+morph | 0.966 ± 0.014 | 0.964 | 0.964 | 0.986 | 0.036 | 0.949–0.979 | 1.00 |
| dinov2_b+morph_logreg | dinov2_b+morph | 0.963 ± 0.020 | 0.963 | 0.963 | 0.982 | 0.040 | 0.942–0.980 | 1.00 |
| dinov2_s_logreg | dinov2_s | 0.961 ± 0.016 | 0.962 | 0.962 | 0.976 | 0.045 | 0.939–0.979 | 1.00 |
| dinov2_l_logreg | dinov2_l | 0.960 ± 0.019 | 0.961 | 0.961 | 0.983 | 0.040 | 0.942–0.978 | 0.99 |
| dinov2_b_logreg | dinov2_b | 0.959 ± 0.018 | 0.957 | 0.957 | 0.980 | 0.045 | 0.935–0.976 | 1.00 |
| morph_svm_rbf | morph | 0.844 ± 0.036 | 0.852 | 0.852 | 0.925 | 0.160 | 0.811–0.889 | 0.84 |
| morph_hist_gbm | morph | 0.829 ± 0.035 | 0.829 | 0.829 | 0.905 | 0.190 | 0.786–0.868 | 0.78 |
| morph_logreg | morph | 0.827 ± 0.032 | 0.839 | 0.839 | 0.919 | 0.175 | 0.797–0.874 | 0.91 |
| morph_ordinal_logreg | morph | 0.823 ± 0.031 | 0.828 | 0.828 | 0.914 | 0.187 | 0.787–0.864 | 0.87 |
| morph_extra_trees | morph | 0.819 ± 0.047 | 0.820 | 0.820 | 0.902 | 0.199 | 0.774–0.862 | 0.74 |
| morph_random_forest | morph | 0.807 ± 0.054 | 0.810 | 0.810 | 0.892 | 0.213 | 0.765–0.852 | 0.75 |
| rule_provisional_grader | rule | 0.257 | 0.321 | 0.321 | 0.575 | 0.835 | 0.227–0.289 | 0.94 |
