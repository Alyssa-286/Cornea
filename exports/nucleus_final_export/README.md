# Nucleus model bundle - nucleus-condition-pilot-1.0.0

> Exploratory experimental-condition pilot (Control / Hypo / Hypo+Met / Met, 7-day series). It predicts resemblance to an experimental condition group. It is NOT a damage-severity grade, not validated across independent corneas, and not a clinical assessment.

**What it predicts:** the experimental condition group (`Control / Hypo / Hypo+Met / Met`) that a Nucleus (DAPI) image most resembles.
**What it does not predict:** Control / Mild / Moderate / Severe damage severity. No expert severity labels exist yet.

## Use

```bash
pip install -r requirements.txt
python predict.py --input sample_inputs --output predictions.csv
```

`predict.py` adds `code/` to the import path and loads `model/selected_pipeline.pkl` after checking its SHA-256
(and the encoder weights' SHA-256) against `model_manifest.json`. It refuses any manifest that is not a Nucleus bundle.

## Model

- Features: `dinov2_small+handcrafted` (CLS + mean patch token (768-d))
- Estimator: `logreg` with `{"C": 0.1}`, fitted on 60 originals + 8 augmented views each
- Selection: highest mean outer-fold macro-F1 (0.683); 2 candidate(s) within 0.01 resolved by pre-declared complexity order (simpler model/feature set preferred)

## Validation (3 x 5-fold stratified group CV, augmentation only inside training folds)

| | value |
|---|---|
| mean outer-fold macro-F1 | 0.676 +- 0.216 |
| mean outer-fold balanced accuracy | 0.703 |
| pooled OOF macro-F1 (mean of 3 repeats) | 0.686 |
| majority baseline macro-F1 | 0.159 |
| magnification-only baseline macro-F1 | 0.221 |
| independent test set | none (no specimen IDs; each condition imaged in its own session) |

See `evaluation/` for every candidate, fold scores, OOF predictions and the confusion matrix, and `MODEL_CARD.md`
for limitations. `sample_inputs/expected_predictions.csv` holds reference outputs: the training images are a
functional check only; the H1 images are a technical inference test with no ground truth.
