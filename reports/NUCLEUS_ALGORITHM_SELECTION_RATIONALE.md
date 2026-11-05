# Nucleus algorithm selection rationale

Design inputs (from the audit): 81 unique images, 77 duplicate families, 1-3 corneas per condition, **0 verified severity
labels**, mixed objectives and zooms. One 2-GPU node (historical SIT values). Staged checkpoints: DINOv2-small (repo-local, pinned)
and ImageNet ResNet18, EfficientNet-B0, MobileNetV3-Large and ConvNeXt-Tiny (`hpc/nucleus/scripts/stage_checkpoints.py`).

**Governing principle.** Model capacity must match the number of *independent labelled groups*, not the number of JPGs
or augmented views. Expect a few to perhaps 20 groups per class. Every candidate therefore has either no learned
backbone (classical, frozen embeddings) or a pretrained backbone with heavy regularisation and early stopping on
group-held-out data. No model is assumed to win: all are compared on identical folds by one pre-registered rule
([`NUCLEUS_EXPERIMENT_PROTOCOL.md`](NUCLEUS_EXPERIMENT_PROTOCOL.md)).

## Summary table

| # | Family | What it can learn | Fit to data size | Overfitting risk | Compute | Decision |
|---|---|---|---|---|---|---|
| B1 | Majority class | Nothing (floor) | n/a | none | trivial | **Include** (reference) |
| B2 | Dummy stratified | Class prior | n/a | none | trivial | **Include** (chance level for macro-F1) |
| B3 | Magnification-only LogReg | Acquisition confound | good | low | trivial | **Include**: tests whether scale/objective alone "predicts" the label |
| C1 | Handcrafted + Logistic Regression (L2) | Linear combination of texture/intensity/shape statistics | **best match** | low | CPU, seconds | **Include, primary interpretable baseline** |
| C2 | Handcrafted + Linear SVM | Max-margin linear boundary | good | low | CPU | Include |
| C3 | Handcrafted + RBF SVM | Smooth non-linear boundary | moderate | medium (γ, C tuned in inner CV) | CPU | Include |
| C4 | Random Forest / Extra Trees | Non-linear interactions, robust to scale | moderate | medium-high with ~10s of groups | CPU | Include (small grid) |
| C5 | HistGradientBoosting / XGBoost | Boosted interactions | **poor** at this size | high | CPU, slower | Include in the full HPC grid only, as a comparison; not expected to win |
| D1 | Frozen ResNet18 embeddings + linear/SVM | Generic ImageNet edge/texture features | good (no backbone training) | low-medium | GPU minutes | **Include** |
| D2 | Frozen EfficientNet-B0 / MobileNetV3 embeddings + linear/SVM | Same, parameter-efficient | good | low-medium | GPU minutes | Include |
| D3 | **Frozen DINOv2-small (CLS + mean patch) + LogReg / linear SVM / RBF SVM** | Self-supervised general visual features | good (no backbone training) | low-medium | GPU minutes | **Include: primary deep candidate** |
| D4 | DINOv2 + handcrafted concatenation | Complementary global + texture | good | medium (dimensionality) | same | Include |
| F1 | ResNet18 fine-tuning (head warm-up 3 epochs, then full, early stop on inner group hold-out) | Domain-adapted CNN features | marginal | **high** | GPU, per fold | Include as the compact CNN fine-tune |
| F2 | EfficientNet-B0 fine-tuning | Same, efficient | marginal | high | GPU | Include (fair comparison with F1) |
| F3 | MobileNetV3-L, ConvNeXt-Tiny fine-tuning | Same | marginal / poor (ConvNeXt 28 M params) | high | GPU | Include in HPC grid for completeness; ConvNeXt is a known over-capacity control |
| O1 | Ordinal LogReg (Frank & Hall) on best feature sets | Ordered thresholds | good | low | CPU | **Include** (severity only) |
| O2 | CORAL / CORN heads on ResNet18 & EfficientNet-B0 | Rank-consistent ordinal deep heads | marginal | high | GPU | Include (severity only) |
| X | ViT/CNN from scratch, NAS, large grids, GAN synthesis, synthetic labels, RL/RLHF | — | none | extreme | — | **Exclude** (see below) |

## Per-family reasoning

### Baselines (B1-B3): required
A model is only interesting if it beats chance (B1/B2) **and** beats the acquisition confound (B3). In the condition
pilot, all Controls are 40X and most treated images are 63X, so B3 is the most important sanity check. A severity model
that does not clearly beat B3 has learned the microscope settings, not damage.

### Handcrafted features + classical ML (C1-C5)
- **Why relevant:** endothelial nuclear damage shows as altered nuclear density, size/shape variation, chromatin
  condensation (pyknosis) and fragmentation. GLCM (co-occurrence texture), rotation-invariant LBP (micro-texture, no
  canonical orientation in en-face mosaics), HOG (outline/edge orientation), Gabor energy and intensity statistics
  summarise these directly. The supervising lab graded PAMR damage with GLCM-type features and ensembles
  (Shilpashree et al. 2023). That is the same tissue and scale but a different marker, so it is analogy, not proof.
- **Strengths:** few parameters, interpretable, stable with small n, fast; scalers fitted inside folds.
- **Weaknesses:** scale-dependent (zoom 0.5-2.0 at 63X); fixed descriptors may miss spatial organisation.
- **Morphology features:** the handcrafted set includes Otsu-threshold blob statistics (count, area, eccentricity,
  nearest-neighbour spacing). This segmentation is **not validated** against manual nuclei. They are kept, but a planned
  ablation reports *handcrafted without morphology*. Any claim about nuclear morphology needs validated segmentation
  (e.g. Cellpose) first.
- **Why linear first:** with tens of groups, an L2 logistic model has the best bias-variance trade-off. Boosting (C5)
  is kept for completeness but is expected to overfit.

### Frozen CNN embeddings (D1-D2)
- **Why:** a fixed ImageNet backbone turns each image into a 512-1280-d descriptor without training the backbone.
  This is the only way to use deep features safely when labels are this scarce.
- **Why it may fail:** ImageNet features describe natural-image edges and objects. A 3-channel confocal DAPI mosaic is
  far from that domain (Raghu et al. 2019).

### Frozen DINOv2 (D3-D4): primary deep candidate
- **Why:** self-supervised features designed to work frozen with linear heads (Oquab et al. 2023). Patch-level
  features capture texture and layout, which suits mosaics of nuclei. The checkpoint is already pinned in the repo,
  so no download is needed.
- **Why not assume it wins:** pretrained on natural images. A large representation (384-d CLS + 384-d mean patch)
  versus tens of samples needs strong regularisation. In the condition pilot, DINOv2 + handcrafted + LogReg ranked first
  (0.676 ± 0.216 macro-F1). The ± 0.216 fold spread is as large as the gaps between candidates, and that result is
  **not** severity evidence.
- **Microscopy-specific encoders:** published ones exist (MAE on cell-painting phenomics; DINO on single-cell crops). None
  is staged locally, and both were trained on different assays and channel layouts. Licence and compatibility review
  is required, so they are excluded now and listed as future work. No domain-specific suitability is claimed.

### Fine-tuned CNNs (F1-F3)
- **Why:** to test whether adapting the backbone to DAPI morphology helps beyond frozen features.
- **Controls against overfitting:** 3 head-only warm-up epochs, low backbone LR (1e-4), weight decay, online
  augmentation from the same catalogue, early stopping on an **inner group hold-out inside the outer training fold**,
  AMP, and an identical outer fold split to the classical runs.
- **Why it may fail:** too few groups. A fine-tuned model that only matches frozen embeddings loses on the simplicity
  tie-break.

### Ordinal methods (O1-O2)
- **Why:** grades are ordered. Confusing Control with Severe is worse than confusing Control with Mild. Ordinal models
  share information across thresholds, and QWK and ordinal MAE reward near-misses.
- **Why it may fail:** each threshold needs examples on both sides. With 2-5 groups per class, the threshold estimates
  are noisy. Ordinal models are compared, not presumed better, and are disabled for the nominal condition task.

### Excluded (X)
- **Training ViTs/CNNs from scratch:** millions of parameters versus tens of groups; no defensible evaluation.
- **Architecture search / big hyperparameter grids:** selection over-fitting (Cawley & Talbot 2010) would exceed real
  differences.
- **GAN/diffusion synthesis of labelled images, synthetic severity labels:** they would create the very signal being
  measured; labels must come from experts.
- **Reinforcement learning / RLHF:** static supervised classification has no sequential decisions or reward signal. RL
  would add variance and no scientific value.

## Primary candidate for the HPC comparison

**Frozen DINOv2-small embeddings (± handcrafted) with an L2 logistic or linear-SVM head**, against the
**handcrafted + logistic regression** baseline, with fine-tuned ResNet18/EfficientNet-B0 and ordinal variants as
challengers. The winner is decided only by the protocol's rule on grouped out-of-fold macro-F1, with ties within 0.01
going to the simpler model.
