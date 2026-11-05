# Nucleus splits

- `train.csv`: the originals used to fit the final exported model (their augmented views are in `../augmented/condition_pilot_train/`).
- `validation.csv`: outer-fold assignment (repeat seed 42) of the 5-fold stratified *group* cross-validation. Validation images are untouched originals. Full assignments for all repeats: `../manifests/nucleus_split_manifest.csv`.
- `test.csv`: **intentionally empty**. No independent specimen/cornea group exists (no cornea IDs; each condition was imaged in its own session), so no genuine held-out test set can be formed. No test score is reported.
