# Feature engineering and measurements

All features come from `severity_rules.measure()` (L143–195), `focus_score()` (L198) and `assess()` (L256), computed on
the watershed label image L and the DAPI plane P. Notation: nuclei i = 1…N are regions of L with area ≥ 8 px; $a_i$ area,
$\bar I_i$ mean DAPI intensity, $\text{sol}_i$ solidity (area / convex-hull area), $c_i$ centroid. "Inner" nuclei do not
touch the image border; shape statistics use inner nuclei when there are ≥ 10 of them, otherwise all.

![Feature extraction](FINAL_VISUALS/algorithm/feature_extraction_workflow.png)

*Figure 1. Feature extraction workflow (algorithm diagram, formulas as implemented).*

## 1. Feature dictionary

| Feature | Definition (as implemented) | Biological interpretation | Unit | Type | Used for grade? | Limitations |
|---|---|---|---|---|---|---|
| `nuclei_count` | N | Cells in the field (one nucleus per endothelial cell, mostly) | count | measured | QC (≥ 15; < 30 lowers confidence) | field size differs by zoom; missed dim nuclei; split nuclei double-count |
| `median_nuclear_area_px` | $\tilde a = \text{median}(a_i^{inner})$ | nuclear size | px² | measured | QC (≥ 40) | pixel units, not comparable across zoom |
| `nuclear_eq_diameter_px` | $D=\sqrt{4\tilde a/\pi}$ | nuclear size | px | derived | normaliser | — |
| **`spacing_index`** | $\text{median}_i\,\text{NN}_i / D$, NN = distance to the nearest other centroid (k-d tree) | Cells spread out after cell loss / enlargement → higher | ratio (scale-free) | derived | **yes** | depends on nuclear size too (nuclear swelling lowers it); oblique sections compress spacing |
| **`spacing_cv`** | $\text{SD}(\text{NN})/\text{median}(\text{NN})$ | spatial disorder; proxy for polymegathism | ratio | derived | **yes** | missed nuclei create long NN distances |
| **`gap_fraction`** | fraction of a 4-px grid of points inside the nuclei's convex hull whose distance to the nearest centroid > 2·median NN | nucleus-free (cell-free) regions | fraction | derived | **yes** | out-of-focus regions and tissue edges mimic gaps (e.g. 10X H1 field) |
| **`area_cv`** | $\text{SD}(a^{inner})/\text{mean}(a^{inner})$ | nuclear pleomorphism / size variability | ratio | derived | **yes** | over-splitting and merging both inflate it |
| **`irregular_fraction`** | fraction with solidity < 0.85 | lobulated / irregular nuclei | fraction | derived | **yes** | kidney-shaped normal nuclei; merged pairs |
| **`condensed_fraction`** | fraction with $a_i < 0.5\tilde a$ **and** $\bar I_i > 1.5\,\text{median}(\bar I)$ | pyknosis / chromatin condensation (apoptosis) | fraction | derived | **yes** | bright small debris; saturation |
| **`fragment_ratio`** | (# mask pieces with area in [0.08 A, 0.25 A), ≥ 4 px) / N, A = typical nuclear area | DNA fragmentation (apoptotic bodies) | ratio | derived | **yes** | noise specks, textured chromatin fragments |
| `foreground_fraction` | fraction of pixels inside any nucleus | nuclear coverage | fraction | derived | no (reported) | zoom-dependent |
| `focus_score` | $10^4\cdot\text{Var}(\nabla^2 G_{\sigma=1}(P))$ | sharpness | a.u. | measured | confidence cap if < 0.5 (none occurred) | depends on content density |
| `saturated_fraction` | fraction of pixels with P ≥ 0.99 | over-exposure | fraction | measured | no (reported) | — |
| `calibrated_nuclear_density_per_mm2` | $N / ((H\,p/1000)(W\,p/1000))$, p = µm/px | ECD surrogate (Ninotta 2026) | nuclei/mm² | estimated | **no** (information only) | H1 only; edge effects in small fields; nucleus ≠ cell in every case |
| `mean_nuclear_area_um2` | $\tilde a\,p^2$ (median, despite the name) | nuclear size | µm² | estimated | no | H1 only; field name says "mean" but the code uses the median |
| `jcs_ecd_band_information_only` | JCS band of the density | clinical context | label | derived | **no** | human clinical thresholds |

## 2. Requested measurements that are not available

| Measurement | Status | Why |
|---|---|---|
| Cell count / cell area / cell-area CV (true polymegathism) | unavailable | no cell-border stain in the exports |
| Hexagonality (pleomorphism) | unavailable | needs cell polygons |
| Junction (ZO-1) / PAMR integrity | unavailable | channels not exported |
| Viability (live/dead) | unavailable | DAPI stains all fixed nuclei |
| Nuclear density for the 64 non-H1 images | unavailable | no pixel size |

## 3. Classification of features

- **Directly measured:** nuclei count, nuclear areas, intensities, solidity, centroids, focus, saturation.
- **Derived (scale-free ratios):** the seven graded indicators.
- **Estimated (need calibration):** density, nuclear area in µm², JCS band.
- **Not biologically validated as severity indicators:** all seven graded indicators. They are plausible proxies chosen
  from the literature on cell loss, polymegathism, cell-free areas and apoptotic nuclear change, but no study links their
  values to Mild/Moderate/Severe.

## 4. Why nuclear density ≠ endothelial cell density in every field
1. Most endothelial cells have one nucleus, but dividing or binucleate cells, and any stromal or debris nuclei in focus,
   break the one-to-one rule.
2. Segmentation errors change N: dim out-of-focus nuclei are missed (density too low; see `Nuc_H1_40X_3`, 1,615/mm²),
   split nuclei double-count.
3. Small high-zoom fields contain 20–35 nuclei, so partial nuclei on the border are a large share. Those fields read high
   (`Nuc_H1_63X_5`/`_7`: 6,588/mm² with 30 nuclei).
4. A tilted or folded sample projects area onto the image plane differently.
5. Pixel size is known only for H1. Typing a guessed pixel size would fabricate a density, so the app requires it from
   metadata.

Well-sampled H1 fields (≥ 80 nuclei) give **3,303–5,490 nuclei/mm²** (`Nuc_H1_63X_2` 3,303 with 167 nuclei;
`63X_3` 5,490; `63X_8` 5,051; `63X_9` 4,444; `20X_1` 4,735; `63X_6` 4,502; `Image23_MIP` 5,435; `10X_1` 2,551 with
tissue-edge gaps). This supports the "about 3,300–5,500" statement for well-sampled fields, with the 10X field as an
exception.

![H1 density](FINAL_VISUALS/charts/h1_calibrated_density.png)

*Figure 2. Calibrated nuclear density for the 17 H1 images (actual data). Small fields overestimate.*

## 5. Feature distributions vs the reference

![Feature distributions](FINAL_VISUALS/charts/feature_distributions.png)

*Figure 3. Each dot is one gradable image; band = reference median ± 2 robust SD (actual data, features.json).*

Observations (verified in the median table of `FINAL_NUCLEUS_DATASET_PROFILE.md`): treated groups sit **at or below**
the Control reference on almost every indicator. Only a handful of images exceed z = 2 on any indicator. Because a
point needs a value *above* the reference, the rule produces almost only CONTROL. This is consistent with the lab's
finding that hypothermic damage is junctional, and it is also affected by the 40X-vs-63X acquisition difference.
