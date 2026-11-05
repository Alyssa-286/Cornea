# Model card - Nucleus experimental-condition pilot

**Version:** nucleus-condition-pilot-1.0.0 · **Marker:** Nucleus (DAPI) only · **Classes:** Control, Hypo, Hypo+Met, Met

**Intended use:** research demonstration of a leakage-safe Nucleus pipeline; shows which experimental condition an image most resembles.
**Not for:** Control/Mild/Moderate/Severe severity grading, clinical, transplantation or storage decisions, PAMR/ZO-1 images.

**Model:** dinov2_small+handcrafted features + logreg `{"C": 0.1}`, fit on 60 originals + 8 augmented views each.

**Cross-validated performance** (StratifiedGroupKFold(5) x 3 repeats (seeds [42, 43, 44]); inner StratifiedGroupKFold(3) for hyper-parameters): macro-F1 0.676 +- 0.216,
balanced accuracy 0.703, pooled OOF MCC 0.646.
Baselines: majority 0.159, magnification-only 0.221.
Training-set macro-F1 1.000 (not a generalisation estimate). **No independent test set.**

**Limitations:** no cornea/specimen IDs, so folds are image-family level, not specimen level; each condition was imaged in its own session,
so acquisition/batch effects are confounded with condition; Controls are all 40X; small classes (Hypo n=7);
probabilities are not calibrated; confidence is not clinical certainty.
