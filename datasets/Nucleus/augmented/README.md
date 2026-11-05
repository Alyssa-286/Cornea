# Generated augmentation outputs (training-only derivatives)

Regenerate with `scripts/nucleus_augment.py`. Every file is listed in `../manifests/nucleus_augmentation_manifest.csv` with its parent image, parent leakage group, transform and seed. Augmented files are **never** independent samples and are never used for validation or testing.

- `condition_pilot_train/` - views of the 60 model-eligible originals, by experimental condition (NOT severity).
- `final_train/<Control|Mild|Moderate|Severe>/` - created only for images with a verified expert severity label (currently 0).
- `unlabeled_preview/` - H1 (deekshaakka) series; explicitly unlabelled, visual preview only.
