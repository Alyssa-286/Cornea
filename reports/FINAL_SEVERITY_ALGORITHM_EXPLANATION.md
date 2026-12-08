# The provisional severity grading algorithm (rubric `nucleus-provisional-rubric-1.0`)

Implementation: `src/cornea_ml/nucleus/severity_rules.py` (283 lines) driven by `scripts/nucleus_provisional_grading.py`.
Every equation below is transcribed from the code; line numbers refer to `severity_rules.py`. Status: **PROVISIONAL,
not expert-validated**. The cut-offs are project-specific.

![Pipeline](FINAL_VISUALS/algorithm/image_processing_pipeline.png)

*Figure 1. Complete image-processing pipeline (algorithm diagram, `scripts/final_visuals_diagrams.py`).*

## 1. Step by step: one image through the system

| # | Step | Input | Operation (exact) | Output | Code | Why | Failure modes |
|---|---|---|---|---|---|---|---|
| 1 | Validation | uploaded bytes / dataset file | extension ∈ {jpg, jpeg, png, tif, tiff, bmp}; size ≤ `max_upload_mb`; batch ≤ `max_batch_images`; PIL must decode | file on disk | `nucleus.py::provisional_severity`; batch: `standard_export` flag from manifest | reject unreadable / oversized input | API does not know the standard-export flag (see §8) |
| 2 | DAPI extraction | image | `convert("RGB")`, take channel 2 (blue), divide by 255 | float plane P ∈ [0,1] | `dapi_plane` L65 | DAPI is the blue channel; R/G hold only noise | a non-blue export would read as empty |
| 3 | Background subtraction | P | B = Gaussian(P, σ = 50); F = max(P − B, 0) | flat-field F | `segment` L80–81 | removes uneven illumination / out-of-focus haze | very large nuclei (> ~σ) partly subtracted |
| 4 | Intensity compression | F | R = √F | R | L84 | lifts dim nuclei relative to bright chromatin so one threshold catches both | amplifies noise in empty areas |
| 5 | Coarse mask (pass 1) | R | Gaussian(R, 3) > Otsu; binary closing with disk r = 3; fill holes; opening r = 1 | coarse mask | `_mask(3.0, 3)` L86–92, L105 | first estimate of what is nucleus | merges touching nuclei |
| 6 | Nuclear scale | coarse mask | area-weighted median component area A (components ≥ 30 px); cap A ≤ π(1.2·r₉₀)² where r₉₀ = 90th percentile of distance-transform peak heights; d = √(4A/π) | typical diameter d (px) | `_typical`, L94–116 | makes every later parameter scale with the nucleus, so 40X and high-zoom 63X are handled | chromatin-textured nuclei can bias A; cap limits it |
| 7 | Final mask (pass 2) | R, d | Gaussian(R, σ = max(1.5, d/12)) > Otsu; closing r = max(1, round(d/10)); fill holes; opening r = 1 | mask M | L118 | smoothing at nuclear scale keeps one nucleus as one object | over-closing merges close neighbours |
| 8 | Fragment count | M | components with 0.08·A ≤ area < 0.25·A (and ≥ 4 px) | `fragments` | L119–122 | DNA fragments (apoptosis sign) | noise specks, split nuclei counted |
| 9 | Small-object removal | M | remove components < max(0.25·A, 8) px | M′ | L123 | fragments are not nuclei | — |
| 10 | Watershed split | M′ | D = Gaussian(EDT(M′), max(1, d/15)); markers = `peak_local_max(D, min_distance = max(0.6d, 3), threshold_abs = 0.12d)`; labels = watershed(−D, markers, mask = M′) | label image L | L124–129 | split touching nuclei | kidney-shaped nuclei split in two; touching pairs with one peak stay merged |
| 11 | QC | L | ≥ 15 nuclei; median area ≥ 40 px; standard export | `insufficient_reasons` | `assess` L256–271 | ratios are unstable on tiny samples | — |
| 12 | Features | L, P | §3 | 7 indicators + extras | `measure` L143–195 | quantify damage-related morphology | see feature report |
| 13 | Reference | Control features | median and robust SD per indicator, leave-one-out for Controls | (μ, s) per indicator | `build_reference` L208–217 | define "untreated" | Controls are 40X, one acquisition group |
| 14 | Grade | features, reference | robust z → points → grade; confidence; soft likelihoods | grade, confidence, rationale | `grade` L220–244 | transparent, explainable rule | cut-offs not validated |
| 15 | Evidence | grade, QC | INSUFFICIENT_EVIDENCE overrides the grade (candidate kept); confidence capped 0.3 | final output | grading script L95–105; `nucleus.py` L466–492 | never present a weak measurement as a grade | — |

Libraries: NumPy, SciPy (`ndimage.gaussian_filter`, `binary_closing`, `binary_fill_holes`, `binary_opening`,
`distance_transform_edt`, `laplace`, `spatial.cKDTree`, `spatial.ConvexHull`), scikit-image (`threshold_otsu`, `label`,
`remove_small_objects`, `peak_local_max`, `watershed`, `regionprops`, `points_in_poly`, `find_boundaries`), Pillow.

![Segmentation workflow](FINAL_VISUALS/algorithm/segmentation_workflow.png)

*Figure 2. Two-pass scale-adaptive segmentation (algorithm diagram).*

![Steps on a real image](FINAL_VISUALS/segmentation/steps_Nuc_MET7_63X_11.png)

*Figure 3. Actual intermediate arrays for `Nucleus/MET/5 mM met 7 days/63x/Nuc_MET7_63X_11.jpg` (sha256 1bba975d…):
original, background-subtracted √ intensity, binary mask (σ = 8.2, closing r = 10), watershed labels with markers,
final overlay, centroids + nearest-neighbour links. Produced by `scripts/final_visuals_data.py` calling
`severity_rules.segment()`. Note the two kidney-shaped nuclei in the centre split in two.*

## 2. How the reference is selected
- Pool = every image whose folder condition is **Control** (untreated) and that passes QC: **11 images, all 40X**
  (`REFERENCE_CONDITION = "Control"`, grading script L37, L84–85).
- The reference is a *distribution*, not a label. Controls are graded too.
- **Leave-one-out**: when a Control image is graded, the reference is rebuilt from the other 10
  (`build_reference(ref_pool, exclude=iid)`, L98). Non-Control images use all 11.
- At least 5 reference images are required, otherwise the script stops (L86).
- The web API uses the **stored full reference** (n = 11) from `features.json`, without leave-one-out, because an
  uploaded file has no identity in the reference.

## 3. Reference statistics (actual, n = 11)

For each indicator k with reference values v:

$$\mu_k = \operatorname{median}(v), \qquad \text{MAD}_k = \operatorname{median}(|v-\mu_k|), \qquad
s_k = \max\big(1.4826\cdot\text{MAD}_k,\ \max(0.10\,|\mu_k|,\ m_k)\big)$$

where $m_k$ = 0.01 (gap fraction), 0.02 (condensed fraction, fragment ratio), 0.001 otherwise (`MIN_SD`, L52, L213–216).
1.4826 × MAD estimates the SD for normal data while resisting outliers. The floor stops near-constant indicators (e.g. gap
fraction is 0 in almost every Control) from turning a trivial value into a huge z.

| Indicator | median μ | 1.4826·MAD | floor | s used | floor active? | Control range |
|---|---|---|---|---|---|---|
| spacing_index | 1.3936 | 0.0813 | 0.1394 | **0.1394** | yes | 1.234–1.663 |
| spacing_cv | 0.2772 | 0.0402 | 0.0277 | **0.0402** | no | 0.208–0.365 |
| gap_fraction | 0.0000 | 0.0000 | 0.0100 | **0.0100** | yes | 0.000–0.002 |
| area_cv | 0.4135 | 0.0805 | 0.0414 | **0.0805** | no | 0.339–0.539 |
| irregular_fraction | 0.2061 | 0.0801 | 0.0206 | **0.0801** | no | 0.080–0.298 |
| condensed_fraction | 0.0000 | 0.0000 | 0.0200 | **0.0200** | yes | 0.000–0.015 |
| fragment_ratio | 0.1452 | 0.0587 | 0.0200 | **0.0587** | no | 0.051–0.228 |

Source: `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json` → `reference_stats`; raw MAD re-computed from the 11
Control rows.

## 4. Normalisation, points and grade

All seven indicators are oriented so that **larger = more damage-like** (`INDICATORS`, sign +1). For image value $x_k$:

$$z_k = \frac{x_k-\mu_k}{s_k}, \qquad
p_k = \begin{cases}2 & z_k>4\\ 1 & 2<z_k\le4\\ 0 & z_k\le 2\end{cases}, \qquad P=\sum_{k=1}^{7}p_k\ (0\ldots14)$$

$$\text{grade}=\begin{cases}\text{CONTROL} & P\le1\\ \text{MILD} & 2\le P\le4\\ \text{MODERATE} & 5\le P\le7\\ \text{SEVERE} & P\ge8\end{cases}$$

(`POINT_CUTS = (2, 4)`, `GRADE_CUTS = (2, 5, 8)`, L46–47, L227–234.) Only one-sided deviations score: a value *below*
the reference (e.g. fewer irregular nuclei) never adds points. A single indicator gives at most 2 points, i.e. at most
MILD; MODERATE needs ≥ 3 indicators abnormal together. This is deliberate protection against a single artefact.

![Grading workflow](FINAL_VISUALS/algorithm/reference_and_grading_workflow.png)

*Figure 4. Reference statistics and grading (algorithm diagram, equations as implemented).*

## 5. Confidence

$$\text{margin}=\min_{b\in\{1.5,\,4.5,\,7.5\}}|P-b|,\qquad c=\min(0.9,\ 0.35+0.15\cdot\text{margin})$$

then $c \le 0.45$ if fewer than 30 nuclei, rounded to 2 decimals (L235–241). The batch script also caps $c \le 0.5$ for
"low focus" (focus score < 0.5, none occurred) and $c \le 0.3$ for INSUFFICIENT_EVIDENCE (L103–105).
Resulting values in this dataset: P = 0 → 0.57; P = 1 or 2 → 0.42; < 30 nuclei → ≤ 0.45; insufficient → 0.30.
Confidence is a **distance-to-boundary heuristic**, not a calibrated probability.

## 6. Rule-derived grade likelihoods (shown as bars in the app)

$$\ell_g = -\frac{(P-c_g)^2}{2\cdot1.5^2},\quad c=(0,\,3,\,6,\,9.5),\qquad q_g=\frac{e^{\ell_g}}{\sum_h e^{\ell_h}}$$

(`_soft_probabilities`, L247–253.) A smoothed picture of where P sits between the cut-offs. Labelled in the app and API as
**"NOT calibrated probabilities"**.

## 7. INSUFFICIENT_EVIDENCE

Assigned (candidate grade kept, confidence ≤ 0.3) when any of:
- non-standard export (crop, different size/format; batch only, from the manifest);
- fewer than 15 nuclei segmented (`MIN_NUCLEI`);
- median nuclear area < 40 px (nuclei too small to measure shape);
- the image cannot be decoded, or fewer than 3 nuclei (no features → no grade).

## 8. Magnification and calibration
- **Magnification is never an input.** Segmentation parameters scale with the per-image nuclear diameter d, and every
  graded indicator is a ratio of lengths or a fraction, so it does not depend on pixel size.
- **Calibration is used only for reporting.** If `pixel_size_um` is known (H1 CZI; or typed by an operator in the app),
  density = nuclei / (H·W·px²) in mm² and the JCS band are added to the output "for information only". They never
  change the grade.
- **Known difference between batch and web.** The batch run passes the manifest's `standard_export` flag. The API passes
  `standard_export=True` for every upload (`nucleus.py` L461), so an uploaded crop is only marked insufficient if it also
  fails the nucleus-count or size test. Example: the 7-nucleus PNG crop is INSUFFICIENT in both; the 44-nucleus PNG crop
  and `Nuc_H7_63X_9.jpg` would be graded through the web while the batch CSV marks them INSUFFICIENT. Controls uploaded to
  the web are graded against n = 11, not leave-one-out n = 10. Neither changed any grade we tested.

![Decision flowchart](FINAL_VISUALS/algorithm/severity_decision_flowchart.png)

*Figure 5. Severity decision and evidence-status flowchart (algorithm diagram).*

## 9. Worked example: `Nuc_MET7_63X_11.jpg` (actual values)

File `Nucleus/MET/5 mM met 7 days/63x/Nuc_MET7_63X_11.jpg`, sha256 `1bba975de08e2fd1216adb757a11b91cb9f4f45b31b08029820e4a81efcc5a55`,
source condition Met (context only), 63X, no pixel size. Typical nuclear diameter d = 98.3 px → σ = 8.2, closing r = 10,
min peak distance 58 px. 23 nuclei segmented.

| Indicator | x (image) | μ (ref) | s (ref) | z = (x−μ)/s | points |
|---|---|---|---|---|---|
| spacing_index | 1.3289 | 1.3936 | 0.1394 | −0.46 | 0 |
| spacing_cv | 0.2709 | 0.2772 | 0.0402 | −0.16 | 0 |
| gap_fraction | 0.0000 | 0.0000 | 0.0100 | 0.00 | 0 |
| area_cv | 0.5914 | 0.4135 | 0.0805 | **+2.21** | **1** |
| irregular_fraction | 0.2174 | 0.2061 | 0.0801 | +0.14 | 0 |
| condensed_fraction | 0.0000 | 0.0000 | 0.0200 | 0.00 | 0 |
| fragment_ratio | 0.3043 | 0.1452 | 0.0587 | **+2.71** | **1** |
| **Total P** | | | | | **2 → MILD** |

- Confidence: margin = |2 − 1.5| = 0.5 → 0.35 + 0.075 = 0.425; 23 < 30 nuclei → cap 0.45 (not binding) → **0.42**.
- Likelihoods: CONTROL 0.331, **MILD 0.645**, MODERATE 0.023, SEVERE 0.000.
- Evidence status: **PROVISIONAL** (gradable, standard export).
- Rationale shown in the app (verbatim): "2 damage points against the untreated-control reference (n=11); abnormal:
  area_cv 0.591 (z +2.2, +1); fragment_ratio 0.304 (z +2.7, +1)".
- **Honest reading.** Figure 3 shows two kidney-shaped nuclei split into halves by the watershed. Splitting creates small
  objects, which raises nuclear-area CV, and the field holds only 23 nuclei. This MILD candidate may be a segmentation
  artefact rather than damage. That is exactly why it carries low confidence and goes to Mam for review.

![MILD example](FINAL_VISUALS/grading/example_mild_Nuc_MET7_63X_11.png)

*Figure 6. The worked example as graded (actual data, grades CSV + features.json).*

For contrast, `Nuc_c_40x_1.jpg` (Control, 117 nuclei). Batch run, leave-one-out n = 10: z = +1.95 spacing index,
−0.51 spacing CV, 0.00 gaps, +1.60 area CV, +0.65 irregular, 0.00 condensed, +1.20 fragments. No z > 2, so P = 0 → CONTROL,
confidence 0.57. Uploaded through the web (full reference n = 11) the z-values shift slightly (+1.93, −0.54, 0, +1.16, …)
and the grade is the same
(`FINAL_VISUALS/grading/example_control_Nuc_c_40x_1.png`).

## 10. What the algorithm is and is not
- It **is** a transparent, deterministic, reproducible measurement-and-rule system whose every grade can be traced to
  numbers and a reason.
- It **is not** a trained model, a clinical standard, or validated against any expert. Its four-level output is a
  research construct until Mam's grades allow agreement statistics (quadratic-weighted κ, confusion matrix).
