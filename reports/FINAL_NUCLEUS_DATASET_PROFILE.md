# Nucleus dataset profile

Sources: `datasets/Nucleus/manifests/nucleus_image_manifest.csv`, `nucleus_czi_metadata.csv`,
`reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv`, `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json`.
All counts were re-computed on 2026-11-06 for this report.

## 1. Inventory

| Item | Count |
|---|---|
| Files catalogued | 131 = 89 primary + 42 alternate exports (kept as reference only) |
| Primary files | 89 |
| Byte-identical extra copies removed | 8 |
| **Unique originals (SHA-256)** | **81** |
| Exact-duplicate groups | 17 |
| Suspected near-duplicate groups (perceptual hash) | 21 |
| Leakage families used for grouped CV (condition pilot) | 77 duplicate families over 81 uniques; 56 groups in the 60-image condition-pilot set |
| Expert severity labels | **0** |
| Cornea / specimen IDs | **0** recorded |

## 2. Composition

![Unique images by magnification](FINAL_VISUALS/charts/dataset_by_magnification.png)

*Figure 1. Unique originals by magnification (actual data, `nucleus_image_manifest.csv`).*

| Condition (folder; context only, never a grade) | 10X | 20X | 40X | 63X | unknown | Total |
|---|---|---|---|---|---|---|
| Control (untreated) | – | – | **11** | – | – | 11 |
| Hypo (hypothermia 7 d) | – | – | 1 | 7 | – | 8 |
| Hypo+Met (hypothermia + metformin 7 d) | – | – | 8 | 8 | – | 16 |
| Met (metformin 2.5 / 5 mM 7 d) | – | – | 8 | 21 | – | 29 |
| H1 (undocumented condition) | 1 | 1 | 4 | 10 | 1 | 17 |
| **Total** | 1 | 1 | 32 | 46 | 1 | **81** |

![Unique images by condition](FINAL_VISUALS/charts/dataset_by_condition.png)

*Figure 2. Unique originals by source experimental condition (actual data). Condition is not severity.*

Acquisition groups (folders): MET 5 mM (18), H1 session (17), Control (11), MET 2.5 mM (11), Hypo+2.5 mM MT (9),
Hypo/MT 7 (8), Hypo+5 mM MT (5), Hypo+2.5 mM MT batch 2 (2).

## 3. Formats and resolution

| Format | Size | Mode | Images | Status |
|---|---|---|---|---|
| JPEG | 1024 × 1024 | RGB | **77** | standard export, gradable |
| JPEG | 2082 × 1410 | RGB | 1 (`Nuc_H7_63X_9.jpg`) | non-standard → INSUFFICIENT |
| PNG | 259 × 232 | RGBA | 1 (`Nuc_H7_MET7_63X_1.png`, Hypo+2.5 mM MT 7 D) | crop → INSUFFICIENT |
| PNG | 396 × 295 | RGBA | 1 (`Nuc_H7_MET7_63X_1.png`, batch 2) | crop → INSUFFICIENT |
| TIFF | 1024 × 1024 | palette | 1 (`2.5 medformin_7D_63X_3.czi nuclei- C=3.tif`) | non-standard, low signal → INSUFFICIENT |

MIP: one unique image is a maximum-intensity projection (`Nuc_H1_Image23_MIP.jpg`). Other H1 `_MIP` files are
byte-identical to their z-stack exports, so they count once.

## 4. Channel identity (verified from pixels)

For the 77 standard exports, per-channel 99th percentiles are **R ≤ 26, G ≤ 25 (JPEG noise) and B 75–253**. All signal is
in the blue channel. The images are **DAPI-only**. The lab's slides document DAPI with Texas-red phalloidin and ZO-1, but
those channels are **not** in these exports. They exist in the CZI originals and the separate PAMR dataset.
Consequence: no cell borders, no junctions, no actin ring.

## 5. Physical calibration

| Series | Images | Pixel size | Source |
|---|---|---|---|
| H1 | 17 | 0.066–0.415 µm/px (63X zoom 0.5–2.0: 0.066–0.242; 40X: 0.104–0.208; 20X 0.208; 10X 0.415) | CZI metadata, single session 2026-09-24 13:06–14:27 |
| 7-day series + Controls | 64 | **unknown** | JPG exports only, no CZI |

So calibrated density (nuclei/mm²) is possible for **17/81** images only. Everything used for grading is scale-free.

## 6. Quality and evidence eligibility

![Eligibility](FINAL_VISUALS/charts/dataset_eligibility.png)

*Figure 3. Image quality and evidence eligibility per condition (actual data, grades CSV).*

| Outcome | Images | Reason |
|---|---|---|
| Gradable | 77 | standard export, ≥ 15 nuclei, median nuclear area ≥ 40 px |
| INSUFFICIENT_EVIDENCE | 4 | the four non-standard exports above (two also have < 15 nuclei) |
| Flagged low signal | 1 | the TIFF (99th percentile < 0.25) |

Visual problems seen in overlays (see `FINAL_VISUALS/segmentation/segmentation_quality_examples.png`): out-of-focus
regions in tilted tissue (dim nuclei missed), dense blurry 40X H1 fields (touching nuclei merge), coarse-chromatin 63X
nuclei split in two, and tissue edges in the 10X field (inflates the gap fraction).

## 7. Acquisition confounding

- All **11 untreated Controls are 40X** and come from one acquisition group (no CZI, so the session date cannot be
  confirmed from metadata; the project records them as a separate session).
- Treated 7-day images are **36/53 at 63X**, from other acquisition groups.
- H1 is one session with an undocumented condition.

Effects:
1. **Biological interpretation.** Any difference between Controls and treated groups mixes treatment with objective,
   zoom, staining batch, focus depth and day. Example: the treated groups show *lower* nuclear irregularity and
   fragmentation than Controls (median irregular fraction Control 0.206 vs Hypo 0.022, Hypo+Met 0.047, Met 0.136). That
   cannot be read as "treatment made tissue healthier"; it is most likely resolution and focus.
2. **Machine learning.** A classifier can learn magnification or session instead of biology. The condition pilot's
   "magnification only" baseline reached macro-F1 0.221 versus 0.159 for majority class, which shows magnification
   carries some label information. Controls were also the easiest class (recall 0.94).
3. **Reference choice.** The provisional grader uses the 40X Controls as its reference, so 63X images are compared
   against a different acquisition. The indicators are ratios (scale-free), which removes pixel scale but not
   resolution, staining or focus effects.

## 8. Median measurements by condition (gradable images)

| Condition | n | nuclei/field | spacing index | spacing CV | gap fraction | nuclear area CV | irregular | condensed | fragments/nucleus |
|---|---|---|---|---|---|---|---|---|---|
| Control (reference) | 11 | 124 | 1.394 | 0.277 | 0.000 | 0.414 | 0.206 | 0.000 | 0.145 |
| Hypo | 7 | 52 | 1.308 | 0.152 | 0.000 | 0.306 | 0.022 | 0.000 | 0.049 |
| Hypo+Met | 14 | 75 | 1.320 | 0.211 | 0.000 | 0.338 | 0.047 | 0.000 | 0.032 |
| Met | 28 | 68 | 1.318 | 0.190 | 0.000 | 0.388 | 0.136 | 0.000 | 0.078 |
| H1 | 17 | 77 | 1.141 | 0.261 | 0.000 | 0.415 | 0.071 | 0.000 | 0.028 |

## 9. What the images support

| Measurement | Supported? |
|---|---|
| Nuclear count, spacing, gaps, size variability, irregularity, condensation, fragments | Yes (scale-free) |
| Calibrated nuclear density | H1 only (17 images) |
| Cell area, polymegathism, hexagonality | No (no borders) |
| Junction / PAMR integrity | No (channel absent) |
| Viability | No (DAPI stains all fixed nuclei) |
| Per-cornea analysis | No (no cornea IDs) |
