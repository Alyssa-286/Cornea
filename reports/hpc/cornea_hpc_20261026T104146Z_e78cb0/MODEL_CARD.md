# Model card — `dinov2_linear_svm` (PAMR experimental source-group pilot)

## Intended use
Exploratory research only. Given one PAMR fluorescence image from the 7-day hypothermia series, the model predicts
which experimental source group it resembles: `h7`, `hm7` or `m7`, matching the archive folders
`PAMR/Hypo/7 day hypo/{40x,63x}/…`.

**Out of scope:**
- **four-class damage-severity grading (Control/Mild/Moderate/Severe)**;
- other markers (ZO-1, Nucleus);
- other time points;
- any clinical or diagnostic decision.

## Model
| Item | Value |
|---|---|
| Backbone | `facebook/dinov2-small` @ `ed25f3a31f01632728cabb09d1542f84ab7b0056`, frozen, CPU; Apache-2.0 |
| Checkpoint SHA-256 | `model.safetensors` `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1` |
| Image preprocessing | first frame → RGB → BitImageProcessor (shortest edge 256, bicubic, centre crop 224, ImageNet mean/std) |
| Representation | concat(CLS token, mean patch token) of the last hidden state → 768-d |
| Head | median imputation → standardisation → linear SVC, `C = 0.01`, `class_weight="balanced"`, Platt probabilities |
| Classes | `h7` = 0, `hm7` = 1, `m7` = 2 (`class_map.json`) |
| Handcrafted features | computed by the inference script for the shared input layout, **but not used** by this model (the estimator reads only the DINOv2 columns) |
| Training data | 64 PAMR images (h7 15, hm7 14, m7 35); `data/training_manifest.csv` with per-image SHA-256 |
| Software | Python 3.12.3, numpy 2.5.4, scikit-learn 1.9.1, torch 2.14.1 (CPU), transformers 4.57.1 (`requirements.txt`) |

## Evaluation
The evaluation used 5 grouped outer folds (duplicate clusters kept together), with up to 3 grouped inner folds for
hyper-parameter selection. All preprocessing was fitted inside the training folds, and the folds were identical to the
classical benchmark.

| Metric | Value |
|---|---|
| Outer-fold macro-F1 | 0.762 ± 0.059 (folds: 0.792, 0.763, 0.841, 0.722, 0.692) |
| Pooled OOF macro-F1 | 0.765 |
| Balanced accuracy | 0.756 |
| Accuracy | 0.828 |
| MCC | 0.708 |
| Macro OvR ROC-AUC | 0.906 |
| Log-loss | 0.521 |
| Per class (precision / recall / F1) | h7 0.87 / 0.87 / 0.87 · hm7 0.67 / 0.43 / 0.52 · m7 0.85 / 0.97 / 0.91 |
| Confusion (rows true h7, hm7, m7) | [13 2 0] [2 6 6] [0 1 34] |
| vs. best handcrafted model (logistic regression, 0.610 ± 0.059) | better on 5/5 folds, mean +0.152 |

Selection followed a pre-declared rule: highest mean outer macro-F1, with a 0.01 tie margin broken by lower SD. Under
it, the linear SVM was chosen over `dinov2_rbf_svm` (0.767 ± 0.075). See `RESULTS_FOR_PROFESSOR.md` for all 15
candidates.

## Limitations and risks
- Each image is its own group (no duplicates were detected), and animal, cornea and field IDs were unavailable. Images
  from the same specimen can therefore appear on both sides of a fold, so the estimates are likely optimistic.
- The proportion of 40x vs 63x images differs between groups. The backbone may use acquisition cues rather than
  biology.
- Weak hm7 recall (0.43): most hm7 errors are predicted as m7.
- No external or independent test set. The probabilities are uncalibrated.
- Requires scikit-learn 1.9.x (`SVC(probability=True)` is deprecated in 1.9 and scheduled for removal in 1.11), and
  pickles are tied to the pinned versions.

## How to use
```bash
pip install -r requirements.txt           # torch CPU wheel is sufficient
python predict.py --self-test             # reproducibility check on 6 bundled training images
python predict.py --input path/to/images --output predictions.csv
```
