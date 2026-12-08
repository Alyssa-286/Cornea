# Nucleus model selection: defence and review Q&A

**Status, stated first:** no severity model has been selected, because no expert severity labels exist (0 of 81 images).
This document defends the *candidate set and the selection procedure*, which are fixed in advance. The winner will be
whichever candidate the pre-registered rule picks on grouped out-of-fold macro-F1. Nothing here claims one network is more
accurate than another.

## 1. Comparison table

| Model family | Why consider it | Why it may fail here | Evidence required to select it |
|---|---|---|---|
| Majority / stratified dummy | Chance floor for macro-F1 | — (reference only) | Never selected; every model must beat it |
| Magnification-only LogReg | Measures the objective/zoom confound (Controls 40X, treated mostly 63X) | — (confound probe) | A model that does not clearly beat it has learned acquisition, not damage |
| Handcrafted (GLCM, LBP, HOG, Gabor, intensity, threshold-morphology) + LogReg / SVM / RF | Small-data baseline; interpretable; the lab graded PAMR with GLCM-type features [lit 4] | Scale-dependent features; misses spatial layout; morphology unvalidated | Grouped CV beats the baselines; the ablation without morphology is reported |
| Boosting (HistGB, XGBoost) | Non-linear interactions | Over-fits with tens of groups | Must beat linear models by > 0.01 macro-F1 to win the tie-break |
| Frozen ResNet18 / EfficientNet-B0 / MobileNetV3 embeddings + linear/SVM | Deep features with no backbone training | ImageNet-to-microscopy domain gap [lit 10] | Same folds; beats handcrafted by > 0.01 |
| Frozen DINOv2-small (± handcrafted) + LogReg / SVM | Strong frozen self-supervised features [lit 3]; pinned locally | Natural-image pretraining; 768-d vs tens of samples | Same folds; beats simpler candidates by > 0.01 |
| Fine-tuned ResNet18 / EfficientNet-B0 (MobileNetV3, ConvNeXt-T as capacity controls) | Adapts features to DAPI morphology | Over-fitting; unstable with few groups | Beats its own frozen version by > 0.01, with consistent folds |
| Ordinal (Frank & Hall LogReg; CORAL / CORN heads) | Uses Control < Mild < Moderate < Severe | Few examples per threshold | Lower ordinal MAE / higher QWK at no macro-F1 cost (> 0.01 tie rule) |

## 2. Selection rule (from the protocol)
1. The same outer StratifiedGroupKFold splits (5 folds, or fewer if a class has < 5 groups) × 3 seeds for every candidate.
2. All tuning inside the outer training fold (inner group CV or inner group hold-out).
3. Rank by mean outer-fold macro-F1. Candidates within 0.01 of the top resolve to the **simplest**.
4. Report the selected model with fold SD, group-bootstrap 95% CI, per-class metrics with group counts, the confusion
   matrix, QWK, ordinal MAE and MCC, together with the baselines.
5. Stage 07 refuses to compare runs whose task, label checksum, manifest checksum or outer folds differ.

## 3. For whichever model is selected, the report will state
- **Why selected:** its rank, margin and fold consistency against every alternative.
- **Why alternatives lost:** lower mean macro-F1 beyond the 0.01 margin, or equal performance at higher complexity.
- **Evidence:** OOF predictions, fold assignments and provenance (`runs_hpc/...`), plus the group bootstrap.
- **Limitations:** few corneas, no external test set, condition/session/objective confounds, one annotator unless a second one exists.

## 4. Review Q&A

**Why supervised learning?** The target is an expert's ordered grade. Supervised learning reproduces a defined reference
standard, and unsupervised clustering would find whatever structure dominates (often magnification or session), not severity.

**Why four classes?** They follow the lab's established grading scheme for endothelial damage (used for PAMR in the 2023
paper). Whether nuclear images support the same four-way distinction is part of what the study tests.

**Why ordinal classification?** The grades are ordered. Predicting Mild for a Severe cornea is a smaller error than
predicting Control. Ordinal models and ordinal metrics (QWK, mean absolute grade error) capture this. We still compare
against nominal models, because ordinal models need enough examples around each threshold.

**Why transfer learning?** With tens of labelled groups, a network cannot learn visual features from scratch. Pretrained
features (frozen first, fine-tuned second) let us use deep representations at a capacity the data can support.

**Why DINOv2?** Its self-supervised features are designed to work *frozen* with a linear head, which is exactly what
a tiny labelled set allows, and the checkpoint is pinned in the repository. It is natural-image pretrained, so the domain
gap is measured by comparing against ImageNet CNNs and handcrafted features. It is not assumed.

**Why compare CNN and transformer embeddings?** They encode different inductive biases (local convolutions vs global
attention over patches). Which transfers better to nuclear mosaics is an empirical question, answered on identical folds.

**Why keep classical ML?** It is the right-sized baseline for small data, it is interpretable, and the lab's PAMR work used
it. If deep features cannot beat it by more than the tie margin, the simpler model is selected.

**Why not train a giant model from scratch?** Millions of parameters against tens of independent samples would memorise
the training folds. Prior medical-imaging work found fine-tuned pretrained CNNs at least as good as from-scratch training.

**Why not reinforcement learning?** This is static classification with a fixed reference label: no environment, no
sequential decisions, no reward. RL would add variance and complexity without scientific value.

**Why augment images?** Endothelial mosaics have no canonical orientation, and small exposure differences are nuisance
variation. Rotations, flips and mild intensity jitter teach the model invariances it should have anyway.

**Why are augmented images not extra samples?** They are transformations of the same field. Augmentation is generated
only inside training folds, linked to its parent, and never used for validation or counted in n.

**Why grouped splits?** Byte-identical copies, re-acquired fields and fields from the same cornea share almost all their
information. Randomly splitting them would test the model on images it has effectively seen. Groups are duplicate
families today and corneas once Mam supplies specimen IDs.

**Why macro-F1?** It weights every class equally regardless of how many images it has. A model cannot score well by
ignoring a rare grade (unlike accuracy).

**How is overfitting addressed?** Low-capacity models first, tuning inside folds (nested), early stopping on group
hold-outs, strong regularisation, a small pre-registered grid, a simplicity tie-break, fold SD and group-bootstrap
intervals, and the magnification-only confound baseline.

**What does model confidence mean?** It is the model's class probability. It is not a calibrated clinical certainty.
With this little data, calibration cannot be validated, so probabilities are shown as model outputs only.

**How are magnifications handled?** They are pooled in the primary analysis, with the magnification-only baseline exposing
the confound. Per-magnification ablations run only where each subset keeps ≥ 2 groups per class. Zoom differences at 63X
(pixel sizes 0.066-0.242 µm) are documented. Physical-scale resampling needs the CZI originals.

**How do we know it generalises to new corneas?** We do not yet. Without cornea IDs and with 1-3 corneas per condition,
cross-validation estimates performance on new *fields*, not new *corneas*. Generalisation needs specimen-grouped CV
and an external set of new corneas.

**What is running on HPC?** Preflight (GPU, NVML, packages, checkpoints, data checksums), then dataset validation and
label gate, frozen-feature extraction, the classical grid, fine-tuning arrays (CE and ordinal), cross-family comparison,
final refit, export and a fresh-process inference test. Every run records commit, config, checksums, seeds, versions
and GPU.

**How does the app use the exported model?** CorneaScope loads a bundle only if its manifest declares
`task_id: severity` with classes exactly `Control, Mild, Moderate, Severe` and its checksums verify. It never falls back to
the condition pilot or a PAMR model. Without such a bundle it shows "severity not available" and the reason.

**What data would most improve this?** In order: (1) expert grades for all 81 images; (2) cornea IDs; (3) more corneas per
grade (≥ 5); (4) CZI originals for pixel size; (5) a second independent grader; (6) an external batch of new corneas.

**Why Nucleus and not PAMR?** PAMR grading already exists from the lab's 2023 work. Nuclear (DAPI) damage is a different and
complementary readout. The two datasets, models and results are kept strictly separate.

**What exactly is the reference label?** An expert grade per image (or per cornea, if Mam decides so) with annotator and
date, imported and validated by `scripts/nucleus_import_annotations.py`. Today there are none.
