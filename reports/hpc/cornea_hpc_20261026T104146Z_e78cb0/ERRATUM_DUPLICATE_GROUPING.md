# Erratum — duplicate images were not kept in the same fold (found 2026-10-26)

**Affects:** every cross-validated number in `RESULTS_FOR_PROFESSOR.md`, `MODEL_CARD.md`,
`model_comparison_all.csv/json`. This covers the classical run `pamr_group_pilot_20261026T105659Z_83b5f61b` and the
DINOv2/hybrid run `dinov2_hybrid_20261026_e78cb0`, which reused the same folds.

## What is wrong
The archive audit (`reports/data_audit.json`) found 3 duplicate clusters among the 64 pilot images:

| Cluster | Images | Relation | Outer test fold used |
|---|---|---|---|
| dup-27db5698e8 | `63x/h7/PAMR_H7_63X_6.jpg`, `63x/h7/PAMR_H7_63X_7.jpg` | exact duplicate (pHash distance 0) | 1 and 2 |
| dup-33338af0fb | `63x/h7/PAMR_H7_63X_3.jpg`, `63x/h7/PAMR_H7_63X_2.jpg` | near duplicate (distance 2) | 3 and 5 |
| dup-e73aa17c84 | `63x/m7/PAMR_MET7_63X_22.jpg`, `63x/m7/PAMR_MET7_63X_18.jpg` | near duplicate (distance 4) | 1 and 3 |

`cornea_ml.train.train_group_pilot` reads the archive with `iter_archive_images` but never calls
`assign_duplicate_groups`. Every image therefore became its own group (64 groups instead of 61), and each member of
the three pairs was placed in a different outer fold. Each of these six images was therefore evaluated while its
duplicate was in the training data.

The earlier statements that duplicates were kept together and that "no duplicates were detected" are incorrect.

## Expected impact
6 of 64 evaluated rows (9%) had a duplicate or near-duplicate in the training fold, so the reported macro-F1 values are
optimistic by an unknown amount. Four of these rows are h7 and two are m7. The ranking of the candidates and the
model-selection decision have not been re-verified under correct grouping.

## Correction (not yet run)
1. Group by the audit's duplicate clusters when building folds: call `assign_duplicate_groups` in
   `train_group_pilot`, or read `duplicate_group` from `manifests/images.csv`.
2. Re-run the classical and DINOv2/hybrid benchmarks. The cached DINOv2 embeddings can be reused; the run takes about
   1 minute of CPU.
3. Re-issue the comparison, model selection and export.

Until then, quote the current numbers only together with this erratum.
