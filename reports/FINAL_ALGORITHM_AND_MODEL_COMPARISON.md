# Algorithm and model comparison

Two completely different tasks were worked on. They are reported separately.

| | **Severity track (main research goal)** | **Condition pilot (appendix)** |
|---|---|---|
| Classes | CONTROL / MILD / MODERATE / SEVERE (+ INSUFFICIENT_EVIDENCE) | Control / Hypo / Hypo+Met / Met (experimental groups) |
| Labels | none from an expert; grades are produced by a rule | folder names |
| Method in use | deterministic rule on measured nuclear features | frozen DINOv2-small + handcrafted features, logistic regression |
| Accuracy | **none can be measured** (no ground truth) | grouped-CV macro-F1 0.676 ± 0.216 — *for conditions, not severity* |

## 1. Severity track: approaches considered

| Method | Task | Actually run? | Result | Strengths | Weaknesses | Decision |
|---|---|---|---|---|---|---|
| Direct published thresholds (JCS ECD bands) | clinical density grade | **Run as information only** on the 17 calibrated H1 images | 16 "Normal (≥ 2000)", 1 "Grade 1" (`Nuc_H1_40X_3`, 1,615/mm², likely focus/segmentation) | published, simple | human clinical bands; calibration for 17/81 only; density only | report, never grade |
| Reference-normalised rule-based grading (robust z, points) | provisional morphological grade | **Yes, all 81 images** | CONTROL 72 · MILD 5 · MODERATE 0 · SEVERE 0 · INSUFFICIENT 4 | needs no labels; transparent; scale-free; every grade has a reason; reproducible | cut-offs project-specific; reference is 40X Controls only; DAPI-only features | **selected (provisional)** |
| Supervised classical ML (LogReg, linear SVM, RF, gradient boosting) on severity labels | four-class severity | **No** | — | code ready (`nucleus_benchmark.py`, task `severity`) | 0 expert labels; the rule's own labels have 0 MODERATE/SEVERE | blocked |
| CNN fine-tuning (ResNet18, EfficientNet-B0, MobileNetV3, ConvNeXt-T) for severity | four-class severity | **No** | — | code ready (`nucleus_finetune.py`, HPC stage 05) | same; CNNs also under-performed even on the easier condition task with ~60 images | blocked |
| Frozen deep features (ResNet18 / EfficientNet / MobileNet / DINOv2) for severity | four-class severity | **No** | — | code ready | no labels | blocked |
| Ordinal heads (CORAL, CORN) | ordered severity | **Implemented, tested on synthetic labels only** (end-to-end test in a temp copy) | no real result | respects order CONTROL < MILD < MODERATE < SEVERE | needs labels in all four classes | blocked |
| Training a model on the rule's own grades | "severity" | **Deliberately not run** | — | — | circular: it would measure how well a model copies the rule, not accuracy; 72/5/0/0 makes 4-class CV impossible (grouped CV needs ≥ 2 groups per class) | rejected |

### Why the rule and not a CNN, today
1. **No ground truth.** There are 0 expert grades. A supervised model needs labels; any metric without them is meaningless.
2. **Class coverage.** The only available grades (from the rule) are 72 CONTROL, 5 MILD, 0 MODERATE, 0 SEVERE. A
   four-class model cannot learn or be evaluated on classes with no examples.
3. **Data size.** 81 unique images from few corneas. On the condition task, fine-tuned CNNs scored 0.28–0.48 macro-F1,
   well below frozen features (0.68). Severity labels would be even scarcer per class.
4. **Explainability for review.** Mam can check every rule grade against a measured number and an overlay. A CNN's grade
   could not be audited this way.
5. **Reusability.** When Mam's grades arrive, the rule becomes a baseline to compare against, and the existing grouped-CV
   machinery runs the supervised comparison unchanged.

## 2. Validation actually done for the rule
- Unit tests on synthetic nucleus lattices: correct nucleus count, density only with pixel size, **simulated cell loss
  raises the grade**, a blank image is INSUFFICIENT, and condition labels can never be emitted (`tests/test_nucleus_severity_rules.py`, 5 tests).
- Visual inspection of overlays at 40X, 63X and high-zoom 63X (all 81 overlays in `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/overlays/`).
- Reproducibility: a fresh in-memory re-run matched the CSV on all 81 images.
- **Not done (cannot be yet):** agreement with an expert (QWK, confusion matrix), inter-rater reliability, external validation.

## Appendix A — Condition pilot (NOT severity)

> These are **experimental-condition** results (Control / Hypo / Hypo+Met / Met). They say nothing about how damaged an
> image is. Source: `exports/nucleus_final_export/evaluation/model_comparison_all.csv` (54 candidates, verified), HPC
> report `reports/NUCLEUS_HPC_DEMO_RESULTS_2026-11-06.md`.

Design: 60 originals (Control 11, Hypo 7, Hypo+Met 14, Met 28; H1 and non-standard exports excluded), 56 leakage groups,
StratifiedGroupKFold(5) × 3 seeds, inner CV for hyperparameters, augmentation of training folds only. No independent test
set. Groups are image families, not corneas.

| Method | Inputs | Actually run? | Outer macro-F1 (mean ± SD, 15 folds) | Decision |
|---|---|---|---|---|
| Logistic Regression | DINOv2-small + handcrafted | yes | **0.676 ± 0.216** (BA 0.703, MCC 0.646) | **selected** (tie rule: within 0.01 of best, simpler) |
| Linear SVM | DINOv2-small + handcrafted | yes | 0.683 ± 0.190 | best mean, but tie → simpler model chosen |
| RBF SVM | frozen ResNet18 | yes | 0.592 ± 0.141 | rejected |
| Linear SVM | frozen EfficientNet-B0 | yes | 0.578 ± 0.125 | rejected |
| Logistic Regression | DINOv2-small alone | yes | 0.566 ± 0.171 | rejected (handcrafted features add ~0.11) |
| Gradient boosting (HistGB) | frozen ResNet18 | yes | 0.551 ± 0.128 | rejected |
| XGBoost | frozen EfficientNet-B0 | yes | 0.544 ± 0.119 | rejected |
| Random Forest | frozen ResNet18 | yes | 0.543 ± 0.137 | rejected |
| Logistic Regression | frozen MobileNetV3-Large | yes | 0.527 ± 0.094 | rejected |
| Linear SVM | handcrafted only | yes | 0.496 ± 0.144 | rejected |
| Fine-tuned ConvNeXt-Tiny (CE) | images | yes | 0.482 ± 0.156 | rejected (over-fits) |
| Fine-tuned ResNet18 (CE) | images | yes | 0.370 ± 0.162 | rejected |
| Fine-tuned EfficientNet-B0 (CE) | images | yes | 0.341 ± 0.119 | rejected |
| Fine-tuned MobileNetV3-Large (CE) | images | yes | 0.282 ± 0.125 | rejected |
| Baseline: magnification only | magnification | yes | 0.221 ± 0.042 | reference |
| Baseline: majority class | — | yes | 0.159 ± 0.010 | reference |
| Ordinal (CORAL/CORN) | — | not run | — | not valid for nominal conditions |

Group bootstrap (2,000 resamples) for the selected model: macro-F1 0.686, 95% CI 0.564–0.788. Per-class recall: Control
0.94, Hypo **0.33**, Hypo+Met 0.62, Met 0.87. Accuracy by magnification: 40X 0.82, 63X 0.71.

![Condition pilot comparison](FINAL_VISUALS/charts/appendix_condition_pilot_comparison.png)

*Figure A1. Condition-pilot comparison (actual data, condition task only).*

Why it is not evidence about severity: classes are treatment groups, not damage grades; each condition was imaged in one
session from 1–3 corneas, so condition is confounded with session and objective (all Controls 40X); and the
magnification-only baseline beats chance.
