# Nucleus severity grading: focused literature review

Prepared 2026-11-05. Machine-readable table: [`nucleus_literature_references.csv`](nucleus_literature_references.csv).

**How references were checked.** Every DOI was resolved against the Crossref registry, and every arXiv ID against
the arXiv API, on 2026-11-05. Title, authors, year and venue match the entries below. One candidate
(Vigueras-Guillén et al., corneal endothelium segmentation, DOI `10.1186/s42490-018-0003-2`) did **not** resolve and
was dropped rather than cited from memory. The JMLR paper [19] has no DOI; its publisher link is given instead. That
check confirms *which paper* is cited. The one-line findings summarise each paper's stated contribution. Before a
manuscript cites a specific number, read the full text. No numbers from these papers are quoted here.

Each statement is tagged **[direct]** (same tissue, marker or task) or **[analogy]** (methodological evidence from
another domain). Almost all evidence for this project is analogy. That is itself a finding: no published work was
located on ML severity grading of DAPI nuclear images of the corneal endothelium.

---

## 1. Reporting and validity standards

CLAIM 2024 [1] and TRIPOD+AI [2] are the reporting frameworks used for the project's protocol
([`NUCLEUS_EXPERIMENT_PROTOCOL.md`](NUCLEUS_EXPERIMENT_PROTOCOL.md)). Both require an explicit **reference standard**
(here, expert severity grades with annotator and date), a clear description of **data partitioning**, and honest
reporting of uncertainty and limitations. TRIPOD+AI targets clinical prediction models. Our task is ex-vivo
laboratory grading, so its items apply by analogy. **Following a checklist makes a study transparent. It does not
make it valid or publishable.** The binding constraints here are label availability and the number of independent
corneas.

## 2. Prior work from the supervising lab [direct: tissue and grade scheme; analogy: marker]

Shilpashree et al. 2023 [4] graded damage to the **perijunctional actomyosin ring (PAMR)** and **ZO-1** of the
corneal endothelium under hypothermic and oxidative stress. According to the abstract, they extracted morphological
features (Hu moments, number of hexagons) and texture features (GLCM, Gabor). They ranked the features with SHAP and
ANOVA and classified with ensemble methods (random forest, bagging, AdaBoost, XGBoost, stacking). PAMR damage was
classified into **Control, Mild, Moderate and Severe**.

Relevance: this is the closest precedent. It uses the same tissue, the same stress models (hypothermia, oxidative
stress) and the same four ordered grades, and it motivates our handcrafted-texture + classical-ML baseline.
**Limit:** it concerns PAMR and ZO-1 (junctional/cytoskeletal markers), **not nuclei (DAPI)**. It does not show that
nuclear images carry the same severity signal, and it does not validate any Nucleus model or feature set. The Nucleus
grades must come from new expert annotation.

## 3. Corneal endothelium biology and image analysis

The corneal endothelium has limited proliferative capacity in vivo [28] [direct: biology]. Damage that causes cell
loss is therefore consequential, which motivates quantitative grading. Published corneal endothelium image analysis
mostly concerns specular microscopy (cell density, hexagonality, segmentation). We located no verified work on ML
grading of DAPI-stained nuclei in ex-vivo endothelium. The candidate segmentation paper was dropped (section 0).

## 4. Deep learning for fluorescence and nuclear microscopy [analogy]

Reviews of deep learning for cellular image analysis [23] and the 2018 Data Science Bowl on nucleus segmentation
across imaging experiments [24] establish that nuclei can be segmented robustly across conditions. Generalist
segmenters such as Cellpose [25] make **per-nucleus morphology** (area, shape, density, fragmentation) a realistic
future feature family. We do **not** use segmentation-derived morphology now: it would first need validation on our
images (different objectives, zooms and pixel sizes; see the dataset audit). Unvalidated masks would add
unquantified error.

## 5. Handcrafted texture descriptors [analogy]

GLCM [15], rotation-invariant LBP [16] and HOG [17] are low-capacity, well-understood descriptors. GLCM summarises
co-occurrence of grey levels (chromatin texture, nuclear packing), LBP captures local micro-texture with rotation
invariance (en-face mosaics have no canonical orientation), and HOG captures local edge orientation (nuclear
outlines). With tens of labelled images, a few hundred fixed features plus a regularised linear model is a
defensible baseline. The lab's PAMR work [4] used GLCM successfully on a related marker. **Caveat:** all three are
scale-dependent, and our images vary in physical pixel size even at the same nominal objective.

## 6. Transfer learning on small medical datasets [analogy]

Fine-tuned pretrained CNNs did at least as well as CNNs trained from scratch on the medical tasks studied by
Tajbakhsh et al. [12]. Training from scratch on ~60-80 images is therefore not considered. Kim et al. [11] review
feature-extractor vs fine-tuning configurations. Raghu et al. [10] found that ImageNet pretraining helps less than
assumed on some medical tasks and that small models can be competitive. This is why ResNet18 [13] and
EfficientNet-B0 [14] are compared against classical baselines rather than assumed superior, and why **frozen**
backbones are evaluated before fine-tuning.

## 7. Self-supervised and foundation encoders [analogy]

DINOv2 [3] provides general-purpose frozen features that work with linear heads across many natural-image
benchmarks. That is exactly the regime a tiny labelled set needs (no backbone training). It was pretrained on natural
images, so the **domain gap to fluorescence microscopy must be measured** against simpler baselines. Microscopy-
specific self-supervised encoders exist: masked autoencoders on large cellular-phenomics corpora [26], and DINO
applied to single-cell fluorescence images [27, preprint]. Neither is staged in this repository. Both were trained on
different assays (multi-channel high-content screening, single-cell crops). Using either would require a licence,
channel-compatibility and preprocessing review first. **No available encoder is specific to fluorescence images of
the corneal endothelium**, so no domain-specific suitability is claimed.

## 8. Ordinal classification [analogy]

Severity is ordered. Frank and Hall [9] decompose a K-class ordinal problem into K-1 cumulative binary problems. This
is used for the classical ordinal logistic model. CORAL [7] and CORN [8] provide rank-consistent ordinal heads for
neural networks. Ordinal metrics follow from weighted kappa [21] (quadratic weighting) and mean absolute grade error.
Ordinal methods are **compared, not assumed better**: with ≤ a few groups per class, threshold estimates are
unstable.

## 9. Leakage-safe evaluation and metrics [analogy]

Leakage, including non-independence between training and test data, is a common cause of over-optimistic ML results
[5]. In this dataset, the main risks are byte-identical copies, re-acquired fields, MIP/non-MIP pairs and many fields
from one cornea. When the same cross-validation both tunes and evaluates a model, the error estimate is optimistically
biased; nested CV avoids this [18]. Over-fitting during model selection can be as large as the difference between
algorithms [19], which justifies a small pre-registered grid and a simplicity tie-break. With small test sets the
evaluation uncertainty is large, and many reported gains fall within it [6]. We therefore report fold-level spread and
the number of independent groups behind every class metric. MCC [20] complements macro-F1 under imbalance. Label-
preserving augmentation [22] is applied only inside training folds and never counted as extra samples.

## 10. Gaps addressed, and evidence still required

| Gap | What this project contributes | Evidence still required |
|---|---|---|
| No ML grading of nuclear (DAPI) damage in corneal endothelium | Leakage-safe pipeline comparing texture, CNN and foundation features on the four-grade scale | Expert grades (currently **0**) and ≥ 2 (preferably ≥ 5) independent groups per class |
| PAMR grading [4] does not transfer to nuclei automatically | Nucleus-specific features and models, kept separate from PAMR | Agreement between nuclear grades and PAMR grades on the same corneas (future) |
| Unknown benefit of foundation features on microscopy | Frozen DINOv2 vs ImageNet CNN vs handcrafted, on identical folds | Results on labelled data; a microscopy-specific encoder after licence review |
| Pseudo-replication (many fields per cornea) | Group-aware CV, duplicate families, specimen IDs supported | Cornea IDs, more corneas per grade, and an external test set of new corneas |
| Scale heterogeneity | Pixel sizes recovered from CZI for the H1 series | CZI originals for the 7-day series; physical-scale resampling |

---

## References

1. Tejani AS, Klontzas ME, Gatti AA, Mongan JT, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiol Artif Intell* 2024. https://doi.org/10.1148/ryai.240300
2. Collins GS, Moons KGM, Dhiman P, Riley RD, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ* 2024;385:e078378. https://doi.org/10.1136/bmj-2023-078378
3. Oquab M, Darcet T, Moutakanni T, Vo H, et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193 (2023). https://arxiv.org/abs/2304.07193
4. Shilpashree PS, Ravi T, Thanuja M, Anupama C, Ranganath SH, Suresh KV, Srinivas SP. Grading the Severity of Damage to the Perijunctional Actomyosin Ring and Zonula Occludens-1 of the Corneal Endothelium by Ensemble Learning Methods. *J Ocul Pharmacol Ther* 2023;39:252-274. https://doi.org/10.1089/jop.2022.0154
5. Kapoor S, Narayanan A. Leakage and the reproducibility crisis in machine-learning-based science. *Patterns* 2023. https://doi.org/10.1016/j.patter.2023.100804
6. Varoquaux G, Cheplygina V. Machine learning for medical imaging: methodological failures and recommendations for the future. *npj Digit Med* 2022. https://doi.org/10.1038/s41746-022-00592-y
7. Cao W, Mirjalili V, Raschka S. Rank consistent ordinal regression for neural networks with application to age estimation. *Pattern Recognit Lett* 2020. https://doi.org/10.1016/j.patrec.2020.11.008
8. Shi X, Cao W, Raschka S. Deep neural networks for rank-consistent ordinal regression based on conditional probabilities. *Pattern Anal Appl* 2023. https://doi.org/10.1007/s10044-023-01181-9
9. Frank E, Hall M. A Simple Approach to Ordinal Classification. *ECML 2001*, LNCS. https://doi.org/10.1007/3-540-44795-4_13
10. Raghu M, Zhang C, Kleinberg J, Bengio S. Transfusion: Understanding Transfer Learning for Medical Imaging. *NeurIPS* 2019; arXiv:1902.07208. https://arxiv.org/abs/1902.07208
11. Kim HE, Cosa-Linan A, Santhanam N, Jannesari M, et al. Transfer learning for medical image classification: a literature review. *BMC Med Imaging* 2022. https://doi.org/10.1186/s12880-022-00793-7
12. Tajbakhsh N, Shin JY, Gurudu SR, Hurst RT, et al. Convolutional Neural Networks for Medical Image Analysis: Full Training or Fine Tuning? *IEEE Trans Med Imaging* 2016. https://doi.org/10.1109/TMI.2016.2535302
13. He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. *CVPR* 2016. https://doi.org/10.1109/CVPR.2016.90
14. Tan M, Le QV. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *ICML* 2019; arXiv:1905.11946. https://arxiv.org/abs/1905.11946
15. Haralick RM, Shanmugam K, Dinstein I. Textural Features for Image Classification. *IEEE Trans Syst Man Cybern* 1973. https://doi.org/10.1109/TSMC.1973.4309314
16. Ojala T, Pietikainen M, Maenpaa T. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI* 2002. https://doi.org/10.1109/TPAMI.2002.1017623
17. Dalal N, Triggs B. Histograms of Oriented Gradients for Human Detection. *CVPR* 2005. https://doi.org/10.1109/CVPR.2005.177
18. Varma S, Simon R. Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics* 2006. https://doi.org/10.1186/1471-2105-7-91
19. Cawley GC, Talbot NLC. On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation. *JMLR* 2010;11:2079-2107. https://jmlr.org/papers/v11/cawley10a.html
20. Chicco D, Jurman G. The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation. *BMC Genomics* 2020. https://doi.org/10.1186/s12864-019-6413-7
21. Cohen J. Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychol Bull* 1968. https://doi.org/10.1037/h0026256
22. Shorten C, Khoshgoftaar TM. A survey on Image Data Augmentation for Deep Learning. *J Big Data* 2019. https://doi.org/10.1186/s40537-019-0197-0
23. Moen E, Bannon D, Kudo T, Graf W, et al. Deep learning for cellular image analysis. *Nat Methods* 2019. https://doi.org/10.1038/s41592-019-0403-1
24. Caicedo JC, Goodman A, Karhohs KW, Cimini BA, et al. Nucleus segmentation across imaging experiments: the 2018 Data Science Bowl. *Nat Methods* 2019. https://doi.org/10.1038/s41592-019-0612-7
25. Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist algorithm for cellular segmentation. *Nat Methods* 2021. https://doi.org/10.1038/s41592-020-01018-x
26. Kraus OZ, Kenyon-Dean K, Saberian S, Fallah M, et al. Masked Autoencoders for Microscopy are Scalable Learners of Cellular Biology. *CVPR* 2024; arXiv:2404.10242. https://arxiv.org/abs/2404.10242
27. Doron M, Moutakanni T, Chen ZS, Moshkov N, et al. Unbiased single-cell morphology with self-supervised vision transformers. *bioRxiv* 2023 (preprint). https://doi.org/10.1101/2023.06.16.545359
28. Joyce NC. Proliferative capacity of the corneal endothelium. *Prog Retin Eye Res* 2003. https://doi.org/10.1016/S1350-9462(02)00065-4
