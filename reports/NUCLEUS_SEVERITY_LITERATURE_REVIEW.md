# Corneal endothelial damage grading: literature review for the Nucleus severity pipeline

Retrieved 2026-11-06 from PubMed/PMC (NCBI E-utilities; abstracts and, where open, full text). General web search was
unavailable in this environment, so every source below was read from its PubMed/PMC record. **Published thresholds** are
quoted exactly. Anything our project proposes is labelled **PROJECT-SPECIFIC**.

## 1. Requested sources

| # | Source (verified) | Grading criteria | Modality / sample | Validation | Limitations | Suitability for our DAPI images |
|---|---|---|---|---|---|---|
| 1 | Shimazaki J, Laing RA, Tsubota K, Kenyon KR. Non-invasive assessment of the donor corneal endothelium using ocular redox fluorometry. *Br J Ophthalmol* 1996;80:69. PMID 8664237, doi:10.1136/bjo.80.1.69 | Abstract: endothelial damage "determined by histological examination" and specular image quality (good / fair / poor); PN/Fp redox ratio rose with **mild** damage and fell with **severe** damage. | Redox fluorometry + specular + electron microscopy; 42 PK recipients + 4 donor corneas | Association with histopathology (p < 0.0001) | The 4-feature table (cell enlargement / surface / junction / Descemet's exposure × Control-Severe) quoted in the project brief **could not be verified**: the PMC copy is a scanned PDF with no machine-readable text. Not used as a published threshold until someone checks the full text | Concept only: histological damage spans mild to severe. Junction and Descemet's features need other stains or EM |
| 2 | Kinoshita S, Amano S, Inoue Y, Ohashi Y, Takahashi H, Tsubota K, et al. [Grading for corneal endothelial damage]. *Nippon Ganka Gakkai Zasshi* 2014. PMID 24640787 (Japanese Corneal Society) | **Published:** Normal ≥ 2000 cells/mm²; Grade 1 1000-2000; Grade 2 500-1000 ("transparency endangered"); Grade 3 < 500 without edema; Grade 4 bullous keratopathy | Clinical (human, in vivo specular) endothelial cell density | Consensus (working group) | Human clinical thresholds; density only | Needs **calibrated** density. Only the H1 series has pixel size (CZI). Species and protocol differ (ex-vivo, likely porcine), so the bands are reported **for information only** |
| 3 | Li D, Li Z, Duan H, Wang X, Lin Z, Dai K, et al. A novel single-cell level evaluation method for corneal endothelial cell function. *npj Digit Med* 2025. PMID 41430388, doi:10.1038/s41746-025-02239-0 (PMC12749521) | **Published (Table 2, CEE-System):** Grade I CD > 2000, XV 0.2-0.28 (normal function); II CD 2000-1000, XV 0.28-0.43; III CD 1000-500, XV 0.43-1.40; IV CD 500-300, XV 1.40-2.67; grade V advanced. XV thresholds 0.27 / 1.49 shown in their Fig. 4d | ML segmentation of **cell boundaries** in endothelial microscopy; injury models; clinical images | XV correlated with mitochondrial function and stress markers; 150 images graded by 9 ophthalmologists (accuracy vs system 0.42-0.54) | Requires single-cell polygons (cell boundaries) | **Not computable** from nuclear staining. Its density bands match the JCS bands |
| 4 | Sierra JS, Pineda J, Rueda D, Tello A, Prada AM, Galvis V, et al. Corneal endothelium assessment in specular microscopy images with Fuchs' dystrophy via deep regression of signed distance maps. *Biomed Opt Express* 2023. PMID 36698671, doi:10.1364/BOE.477495 | Morphometry (density, mean cell area) + guttae detection | UNet on clinical specular images | Agreement with manual ground truth: density difference −41.9 cells/mm² (95% CI −306 to 223) | Specular, human, cell borders | Method analogy only: deep segmentation then morphometry. No nuclei |
| 5 | McMullen AJ, Dantsoho ZA, Chamness S, Brunelle J, Martiz J, Khalifa YM, et al. Investigating the Tolerance of Corneal Endothelial Cells to Surgical Fluid Pressure Using Intact Porcine Eyes. *Transl Vis Sci Technol* 2024. PMID 39570617, doi:10.1167/tvst.13.11.27 | Percentage of CEC injury/death (PCI) from nucleic-acid viability dyes | **Porcine** eyes, fluorescence microscopy, n = 8-9 per group, deionised-water positive control | Positive control separated from sham | Viability dyes (live/dead), not grades | **Closest analogue:** a nucleic-acid fluorescence readout in porcine endothelium, quantified per cell. Our DAPI stains all nuclei (fixed tissue), so live/dead cannot be separated |

## 2. Additional primary sources

| Source | Finding relevant to us | Use |
|---|---|---|
| Ninotta S, et al. *Sci Rep* 2026, PMID 41501526, doi:10.1038/s41598-026-35103-6 | Endothelial density measured from **Hoechst** nuclear staining ("Hoechst-based ECD") reproduced the between-group ECD difference found by conventional ECD (Hoechst-based 2025 vs 1775; conventional 2150 vs 1708 cells/mm², control vs deswelled); viability by Hoechst/Calcein-AM. Not a formal agreement study | **Basis for nuclear-count density as an ECD surrogate** |
| Sagnial T, et al. *Sci Rep* 2025, PMID 40032926, doi:10.1038/s41598-025-91512-z | Hoechst-Calcein labelling protocol for endothelial viability counting; inter-operator variability | Supports nuclear counterstain counting; shows viability needs a second dye |
| Benetz BAM, et al. *Transl Vis Sci Technol* 2024, PMID 39177992, doi:10.1167/tvst.13.8.40 | Self-supervised DL on 15,138 donor images; automated ECD within 10% of manual for 81-93% | Automated density is feasible with **cell-border** images and large data |
| Cho KS, et al. *Invest Ophthalmol Vis Sci* 1999, PMID 10102288 | Oxidative injury of bovine endothelial cells: **chromosomal condensation and fragmentation** in apoptotic cells, membrane lysis in necrosis | Biological basis for condensed and fragmented nuclei as injury signs |
| Thanuja MY, Suma BS, Dinesh D, Ranganath SH, Srinivas SP. *J Ocul Pharmacol Ther* 2021, PMID 34227869, doi:10.1089/jop.2021.0036 | Porcine endothelial cells under hypothermia: microtubule disassembly, **PAMR destruction and ZO-1 displacement**; attenuated by Epothilone B | Same lab and model: hypothermic damage is primarily cytoskeletal/junctional, which DAPI does not show |
| Shilpashree PS, et al. *J Ocul Pharmacol Ther* 2023, doi:10.1089/jop.2022.0154 | Control / Mild / Moderate / Severe grading of **PAMR and ZO-1** damage with GLCM, Hu moments and hexagon counts + ensembles | The lab's four-grade scheme, for junctional markers, not nuclei |
| Rouhbakhshzaeri M, et al. *J Cataract Refract Surg* 2019, PMID 30527441 | Reproducible porcine ex-vivo endothelial injury (phaco) quantified by trypan-blue cell loss % | Porcine injury quantified as % cell loss |
| Lee BJ, et al. *Invest Ophthalmol Vis Sci* 2026, PMID 41789845 | Porcine and human endothelial cells: dose-dependent loss of viability and apoptosis (TUNEL) with oxidative injury | Apoptosis markers beyond DAPI morphology |

## 3. What the literature supports for our data

1. **Calibrated nuclear-count density** is an accepted ECD surrogate (Hoechst-based ECD), but only with known pixel size.
   Published density bands (JCS, CEE-System) are **human clinical** thresholds. Applying them to ex-vivo (likely porcine)
   tissue imaged at different depths is not validated, so we report the band and do not grade on it.
2. **Cell-border morphometry** (cell area CV, hexagonality, Xin-Value) is the main published basis for mild vs moderate
   damage. It **cannot** be measured from DAPI alone.
3. **Nuclear injury signs** (condensation, fragmentation) are documented in endothelial apoptosis. No published
   *thresholds* turn their frequency into Mild / Moderate / Severe.
4. **Junction damage** (PAMR, ZO-1) is the lab's own damage readout for hypothermia. It lives in other channels.

**Consequence:** any four-class grade from our DAPI images uses **project-specific** cut-offs on nuclear indicators
(`docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md`). It is a research construct until an expert validates it.
