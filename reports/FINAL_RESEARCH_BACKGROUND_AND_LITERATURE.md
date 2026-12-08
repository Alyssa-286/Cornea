# Research background and literature (CorneaScope Nucleus track)

Sources are the PubMed/PMC- and Crossref-verified records already collected in this repository
(`reports/NUCLEUS_SEVERITY_LITERATURE_REVIEW.md`, `reports/NUCLEUS_LITERATURE_REVIEW.md`,
`reports/nucleus_literature_references.csv`). No new citations were added for this document. Where a statement is general
background rather than a finding of a listed paper, it is marked *background*.

## 1. The research problem

The lab studies how corneal endothelium responds to stress (hypothermic storage, metformin treatment and their combination)
in ex-vivo tissue. It wants CorneaScope to tell, from a microscopy image, **how damaged** the endothelium is, on a
four-level scale: **CONTROL (normal) · MILD · MODERATE · SEVERE**.

The images available to the Nucleus track are DAPI nuclear-stain exports. The question this project answers is therefore:
*How much of a four-level damage grade can be measured honestly from nuclei alone, and what is needed for the rest?*

## 2. Scientific background

### 2.1 The corneal endothelium (*background*; Joyce 2003, *Prog Retin Eye Res*)
A single layer of flat, mostly hexagonal cells on Descemet's membrane at the back of the cornea. Its pump and barrier
functions keep the stroma dehydrated and transparent. Human endothelial cells have very limited proliferative capacity
in vivo (Joyce 2003), so lost cells are replaced mainly by neighbours spreading out.

### 2.2 Why damage matters and how it shows
| Change | What happens | What measures it |
|---|---|---|
| Cell loss | Fewer cells per mm² (lower endothelial cell density, ECD) | Calibrated cell or nucleus count per area |
| Enlargement | Remaining cells spread to cover gaps | Mean cell area; in nuclear terms, wider nucleus spacing |
| Polymegathism | Greater variation in cell size | Cell-area CV (needs cell borders) |
| Pleomorphism | Loss of hexagonal shape | % hexagonal cells (needs cell borders) |
| Junction damage | Tight-junction (ZO-1) and peri-junctional actomyosin ring (PAMR) disruption | ZO-1 / phalloidin channels |
| Nuclear injury | Condensation (pyknosis), fragmentation in apoptosis | DAPI/Hoechst morphology (Cho 1999) |
| Bare areas | Cell-free regions exposing Descemet's membrane | Border stain, histology, SEM; nucleus-free gaps only as an analogue |

### 2.3 Markers
- **ZO-1** marks tight junctions and outlines every cell. It gives cell borders, area, hexagonality and junction integrity.
- **Phalloidin (F-actin / PAMR)** shows the peri-junctional actin ring. The lab's hypothermia work shows damage here
  first (Thanuja 2021).
- **DAPI / Hoechst** stain DNA, i.e. nuclei only.

### 2.4 What DAPI can and cannot tell us
DAPI gives nucleus **position, size, shape and brightness**. From that we can derive nuclear count (and density if the pixel
size is known), spacing, spacing variability, nucleus-free gaps, nuclear size variability, irregular shapes, condensed
nuclei and DNA fragments.

DAPI **cannot** show cell borders, so it cannot give cell area, cell-area CV (polymegathism), hexagonality (pleomorphism),
tight-junction or PAMR integrity, or live/dead status (DAPI stains fixed nuclei regardless of viability).
Most published mild-versus-moderate criteria rely on exactly these border-based features.

## 3. Why four levels, and the four different tasks that are easy to confuse

A four-level scale lets the lab rank interventions, not just say "damaged or not". It mirrors published clinical scales
(JCS density bands; CEE-System grades) and the lab's own PAMR/ZO-1 Control/Mild/Moderate/Severe scheme (Shilpashree 2023).

| Task | Question | Labels come from | Exists in this project? |
|---|---|---|---|
| **Experimental-condition classification** | Which treatment group was this image taken from? | Folder names (Control, Hypo, Hypo+Met, Met) | **Yes**: the condition pilot (DINOv2 + LogReg). *Not severity* |
| **Morphological damage assessment** | How abnormal are the measured nuclei relative to untreated tissue? | Measurements vs a reference | **Yes**: provisional rule-based grader |
| **Clinical severity grading** | Where does this endothelium fall on a clinical scale? | Published thresholds (e.g. JCS ECD bands) | Only as *information* (calibrated density for H1; human thresholds) |
| **Expert-validated severity classification** | What grade would the expert give, and can a model reproduce it on new corneas? | Mam's independent grades | **No** — 0/81 graded; blocked |

**The Control/Hypo/Hypo+Met/Met condition-pilot model is NOT a severity model.** A treated image is not automatically
damaged, and a treatment folder name is not a grade. The software enforces this: condition labels can never appear in a
severity response (tested in `test_grade_vocabulary_never_condition_labels` and the backend routing tests).

## 4. Literature review

Published thresholds are quoted as recorded in the repository's verified review. Anything this project proposes is
labelled **project-specific**.

| # | Title / authors | Year · journal | DOI / ID | Modality · sample | Grading / measurement | Reported result | Relevance | Limits for our data |
|---|---|---|---|---|---|---|---|---|
| 1 | *Grading for corneal endothelial damage.* Kinoshita S, Amano S, Inoue Y, Ohashi Y, Takahashi H, Tsubota K, et al. (Japanese Corneal Society) | 2014 · Nippon Ganka Gakkai Zasshi | PMID 24640787 | Clinical specular microscopy · human | ECD bands | Normal ≥ 2000 cells/mm²; G1 1000–2000; G2 500–1000; G3 < 500; G4 bullous keratopathy | Published density scale; we report the band for calibrated H1 images | Human, in vivo; needs calibration (H1 only); species/protocol differ → **information only** |
| 2 | *A novel single-cell level evaluation method for corneal endothelial cell function.* Li D, Li Z, Duan H, Wang X, Lin Z, Dai K, et al. | 2025 · npj Digit Med | 10.1038/s41746-025-02239-0 | ML segmentation of cell boundaries · injury models + clinical | CEE-System: grades I–V from density + Xin-Value | Table 2 bands (e.g. grade I CD > 2000, XV 0.2–0.28); XV correlated with mitochondrial function; 9 ophthalmologists 0.42–0.54 agreement vs system | Shows a five-level functional scale; lists cell loss, polymegathism, cell-free areas as damage signs | Requires cell polygons → **not computable from DAPI** |
| 3 | *Non-invasive assessment of the donor corneal endothelium using ocular redox fluorometry.* Shimazaki J, Laing RA, Tsubota K, Kenyon KR | 1996 · Br J Ophthalmol 80:69 | 10.1136/bjo.80.1.69 | Redox fluorometry + specular + EM · 42 recipients, 4 donor corneas | Histological damage, mild vs severe | Redox ratio rose with mild and fell with severe damage (p < 0.0001) | Damage spans mild to severe histologically | The 4-feature grading table quoted in the original brief could **not be verified** (scanned PDF). Not used |
| 4 | *Corneal endothelium assessment in specular microscopy images with Fuchs' dystrophy via deep regression of signed distance maps.* Sierra JS, Pineda J, Rueda D, et al. | 2023 · Biomed Opt Express | 10.1364/BOE.477495 | UNet on specular images · human | Density, cell area, guttae | Density difference −41.9 cells/mm² (95% CI −306 to 223) vs manual | Method analogy: segment → morphometry | Specular, cell borders, human |
| 5 | *Investigating the Tolerance of Corneal Endothelial Cells to Surgical Fluid Pressure Using Intact Porcine Eyes.* McMullen AJ, Dantsoho ZA, Chamness S, et al. | 2024 · Transl Vis Sci Technol | 10.1167/tvst.13.11.27 | Fluorescence, nucleic-acid viability dyes · porcine, n = 8–9/group | % injured cells | Positive control separated from sham | **Closest analogue**: per-cell nuclear-dye readout in porcine endothelium | Live/dead dyes; our DAPI cannot separate live/dead |
| 6 | Ninotta S, et al. | 2026 · Sci Rep | 10.1038/s41598-026-35103-6 | Hoechst nuclear staining · ex vivo | Hoechst-based ECD | Reproduced the between-group difference of conventional ECD (2025 vs 1775 Hoechst; 2150 vs 1708 conventional) | **Basis for nuclear-count density as an ECD surrogate** | Not a formal agreement study |
| 7 | Sagnial T, et al. | 2025 · Sci Rep | 10.1038/s41598-025-91512-z | Hoechst–Calcein labelling | Viability counting protocol, inter-operator variability | — | Supports nuclear counterstain counting | Viability needs a second dye |
| 8 | Cho KS, et al. | 1999 · Invest Ophthalmol Vis Sci | PMID 10102288 | Bovine endothelial cells, oxidative injury | Morphology of apoptosis/necrosis | Chromosomal condensation and fragmentation in apoptotic cells | Biological basis for condensed / fragmented nuclei indicators | No severity thresholds |
| 9 | Thanuja MY, Suma BS, Dinesh D, Ranganath SH, Srinivas SP | 2021 · J Ocul Pharmacol Ther | 10.1089/jop.2021.0036 | Porcine endothelial cells, hypothermia | PAMR, ZO-1, microtubules | PAMR destruction and ZO-1 displacement; attenuated by Epothilone B | **Same lab and model**: hypothermic damage is cytoskeletal/junctional | DAPI does not show it |
| 10 | Shilpashree PS, et al. | 2023 · J Ocul Pharmacol Ther | 10.1089/jop.2022.0154 | PAMR and ZO-1 images | Control/Mild/Moderate/Severe; GLCM, Hu moments, hexagon counts, ensembles | Four-grade scheme for junction markers | The lab's own four-level scale | Junction channels, not nuclei |
| 11 | Benetz BAM, et al. | 2024 · Transl Vis Sci Technol | 10.1167/tvst.13.8.40 | Self-supervised DL · 15,138 donor specular images | Automated ECD | Within 10% of manual for 81–93% | Automated density works with border images and large data | Not nuclei; data scale far above ours |
| 12 | Rouhbakhshzaeri M, et al. | 2019 · J Cataract Refract Surg | PMID 30527441 | Porcine ex vivo, trypan blue | % cell loss after phaco | Reproducible injury model | Porcine injury quantified as % loss | Different stain |
| 13 | Lee BJ, et al. | 2026 · Invest Ophthalmol Vis Sci | PMID 41789845 | Porcine and human cells, oxidative injury | Viability, TUNEL | Dose-dependent apoptosis | Apoptosis markers beyond DAPI morphology | — |

Methodological references used for the ML design (all verified in `reports/nucleus_literature_references.csv`): CLAIM 2024
(Tejani et al., 10.1148/ryai.240300), TRIPOD+AI (Collins et al.), DINOv2 (Oquab et al.), leakage (Kapoor & Narayanan 2023),
medical-imaging ML pitfalls (Varoquaux & Cheplygina 2022), CORAL/CORN ordinal regression (Cao et al.; Shi et al.), Frank &
Hall 2001 ordinal classification, Varma & Simon 2006 and Cawley & Talbot 2010 (selection bias / nested CV), Chicco & Jurman
2020 (MCC), Cohen 1968 (weighted kappa), Stringer et al. (Cellpose), Moen et al. 2019 (deep learning for cellular image
analysis).

## 5. Verified findings vs project-specific methods

| Statement | Status |
|---|---|
| JCS ECD bands, CEE-System bands | **Published** (quoted) |
| Hoechst/DAPI nuclear count can serve as an ECD surrogate when calibrated | **Published** (Ninotta 2026; Sagnial 2025), not a formal agreement study |
| Condensation/fragmentation are signs of endothelial apoptosis | **Published** (Cho 1999) |
| Hypothermic damage in this model is junctional (PAMR/ZO-1) | **Published** (Thanuja 2021, same lab) |
| Seven scale-free nuclear indicators, robust z vs untreated controls, 1/2 points at z > 2/4, grade cuts 2/5/8 | **Project-specific**; no publication supports these cut-offs |
| Spacing index as a cell-loss/enlargement surrogate; nucleus-free gaps as a cell-free-area analogue | **Project-specific** proxies, biologically plausible, not validated |

## 6. Consequence for the project
The literature supports a **nuclear measurement** layer (density where calibrated, nuclear injury signs) but not a full
four-level severity grade from DAPI alone. Mild-versus-moderate distinctions in the literature come mostly from cell
borders and junctions. The current grader is therefore a provisional research construct, and the decisive next input is
Mam's grading plus junction channels of the same fields.
