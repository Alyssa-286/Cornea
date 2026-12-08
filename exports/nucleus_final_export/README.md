# Nucleus model bundle - nucleus-condition-pilot-2.0.0-hpc

> Exploratory experimental-condition pilot (Control / Hypo / Hypo+Met / Met, 7-day series). It predicts resemblance to an experimental condition group. It is NOT a damage-severity grade, not validated across independent corneas, and not a clinical assessment.

Task: experimental-condition pilot (Control / Hypo / Hypo+Met / Met) - NOT severity. Selected: **dinov2_small+handcrafted/logreg** (classical). highest mean outer-fold macro-F1 (0.683); 2 candidate(s) within 0.01 resolved by pre-declared complexity (simpler preferred).

```bash
pip install -r requirements.txt
python predict.py --input sample_inputs --output predictions.csv
```

| cross-validation (3 x 5 stratified group folds) | value |
|---|---|
| mean outer-fold macro-F1 | 0.676 +- 0.216 |
| mean outer-fold balanced accuracy | 0.703 |
| QWK (pooled, repeat 1) | - |
| ordinal MAE (pooled, repeat 1) | - |

| class | precision | recall | F1 | n |
|---|---|---|---|---|
| Control | 0.769 | 0.909 | 0.833 | 11 |
| Hypo | 0.250 | 0.143 | 0.182 | 7 |
| Hypo+Met | 0.583 | 0.500 | 0.538 | 14 |
| Met | 0.806 | 0.893 | 0.847 | 28 |

Training data: 60 originals, {'Control': 11, 'Hypo': 7, 'Hypo+Met': 14, 'Met': 28}; groups per class {'Control': 10, 'Hypo': 6, 'Hypo+Met': 13, 'Met': 27}. Grouping: exploratory experimental-condition pilot; NOT severity. Evaluation files: `evaluation/`. Checksums: `SHA256SUMS.txt`.
