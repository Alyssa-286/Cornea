# Results (provisional severity grading)

Source of truth: `reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv` (81 rows, rubric `nucleus-provisional-rubric-1.0`,
written by commit `c355d48`). On 2026-11-06 the grader was re-run in memory and matched the CSV on every image.

> **These are grade distributions, not model performance.** No expert grade exists, so no accuracy, sensitivity,
> confusion matrix or κ can be computed. No such chart is included.

## 1. Grade distribution

| Grade | Images |
|---|---:|
| CONTROL | 72 |
| MILD | 5 |
| MODERATE | 0 |
| SEVERE | 0 |
| INSUFFICIENT_EVIDENCE | 4 |
| **Total** | **81** |

![Grades](FINAL_VISUALS/charts/grade_distribution.png)

*Figure 1. Provisional grade distribution (actual data).*

Damage points across all 81: P = 0 for 67 images, P = 1 for 7, P = 2 for 6 (5 MILD + 1 insufficient candidate),
P = 4 for 1 (insufficient TIFF candidate). No image reached 5 points.

## 2. By source condition and magnification

| Condition | CONTROL | MILD | MOD | SEV | INSUFF. | Total |
|---|---|---|---|---|---|---|
| Control (reference, leave-one-out) | 11 | 0 | 0 | 0 | 0 | 11 |
| H1 (undocumented) | 14 | 3 | 0 | 0 | 0 | 17 |
| Hypo | 7 | 0 | 0 | 0 | 1 | 8 |
| Hypo+Met | 14 | 0 | 0 | 0 | 2 | 16 |
| Met | 26 | 2 | 0 | 0 | 1 | 29 |
| **Total** | **72** | **5** | **0** | **0** | **4** | **81** |

| Magnification | CONTROL | MILD | INSUFF. |
|---|---|---|---|
| 10X | 0 | 1 | 0 |
| 20X | 1 | 0 | 0 |
| 40X | 30 | 2 | 0 |
| 63X | 40 | 2 | 4 |
| unknown | 1 | 0 | 0 |

![By condition](FINAL_VISUALS/charts/grade_by_condition.png)
![By magnification](FINAL_VISUALS/charts/grade_by_magnification.png)

*Figures 2–3. Grades by condition and by magnification (actual data).*

## 3. Confidence

| Grade | Confidence | Images | Why |
|---|---|---|---|
| CONTROL | 0.57 | 51 | 0 points, ≥ 30 nuclei |
| CONTROL | 0.45 | 14 | 0 points, < 30 nuclei (cap) |
| CONTROL | 0.42 | 7 | 1 point (close to the MILD boundary) |
| MILD | 0.42 | **5 (all)** | 2 points, just over the boundary |
| INSUFFICIENT_EVIDENCE | 0.30 | 4 | insufficient cap |

![Confidence](FINAL_VISUALS/charts/confidence_distribution.png)

*Figure 4. Confidence distribution (actual data).* No grade exceeds 0.57, which is the expected behaviour for a rule
with no validated cut-offs.

## 4. The five MILD candidates (all low confidence 0.42)

| Image | Condition · mag | Nuclei | Scoring indicator(s) | Likely explanation (from overlays) |
|---|---|---|---|---|
| `Nuc_H1_10X_1.jpg` | H1 · 10X | 461 | gap_fraction 0.060 (z +6.0, +2) | tissue edge / low magnification: gaps are probably outside the tissue |
| `Nuc_H1_40X_2.jpg` | H1 · 40X | 43 | area_cv 0.796 (z +4.7, +2) | dense blurry field, merged and missed nuclei |
| `Nuc_H1_40X_3.jpg` | H1 · 40X | 73 | area_cv 0.820 (z +5.1, +2) | same; also the lowest density (1,615/mm²) |
| `Nuc_MET7_63X_3.jpg` | Met · 63X | 24 | area_cv 0.750 (z +4.2, +2) | few nuclei, high zoom |
| `Nuc_MET7_63X_11.jpg` | Met · 63X | 23 | area_cv 0.591 (+1), fragment_ratio 0.304 (+1) | kidney-shaped nuclei split by watershed |

None is a convincing biological damage signal on its own. They are the right images to show Mam first.

## 5. INSUFFICIENT_EVIDENCE (4)

| Image | Reason | Candidate |
|---|---|---|
| `Nuc_H7_63X_9.jpg` (Hypo) | non-standard export (2082 × 1410) | CONTROL (71 nuclei, 0 pts) |
| `Nuc_H7_MET7_63X_1.png` (Hypo+Met, batch 1) | crop 259 × 232 | CONTROL (44 nuclei) |
| `Nuc_H7_MET7_63X_1.png` (Hypo+Met, batch 2) | crop 396 × 295; 7 nuclei < 15 | MILD (fragment_ratio z +7.3) |
| `2.5 medformin_7D_63X_3.czi nuclei- C=3.tif` (Met) | non-standard TIFF, low signal; 5 nuclei | MILD (4 pts) |

## 6. Reference statistics (Controls, n = 11)

| Indicator | median | robust SD used |
|---|---|---|
| spacing_index | 1.394 | 0.139 (floor) |
| spacing_cv | 0.277 | 0.040 |
| gap_fraction | 0.000 | 0.010 (floor) |
| area_cv | 0.414 | 0.080 |
| irregular_fraction | 0.206 | 0.080 |
| condensed_fraction | 0.000 | 0.020 (floor) |
| fragment_ratio | 0.145 | 0.059 |

![z heatmap](FINAL_VISUALS/charts/reference_vs_sample_zscores.png)

*Figure 5. Robust z per indicator for the 77 gradable images; only z > 2 scores (actual data).*

![Feature distributions](FINAL_VISUALS/charts/feature_distributions.png)

*Figure 6. Feature distributions vs the reference band (actual data).*

## 7. Verification of the stated observations

| Statement | Verified? | Evidence |
|---|---|---|
| 72 / 5 / 0 / 0 / 4 | **Yes** | CSV + re-run |
| All MILD are low confidence | **Yes** | all 0.42 |
| Calibrated density ~3,300–5,500 /mm² for well-sampled H1 fields | **Yes** (≥ 80-nucleus fields: 3,303–5,490; exception: 10X edge field 2,551) | grades CSV |
| Treated groups look *less* disordered than Controls | **Yes** for irregularity, fragments, spacing CV, area CV medians | dataset profile §8 |
| This means treatment improved health | **No — not supported.** Controls are 40X from one acquisition group; treated mostly 63X | acquisition confound |

## 8. Image-level examples

| Type | File |
|---|---|
| Actual CONTROL | `FINAL_VISUALS/grading/example_control_Nuc_c_40x_1.png` |
| Actual MILD (low confidence) | `FINAL_VISUALS/grading/example_mild_Nuc_MET7_63X_11.png` |
| Actual INSUFFICIENT_EVIDENCE | `FINAL_VISUALS/grading/example_insufficient_evidence_Nuc_H7_MET7_63X_1.png` |
| Good / difficult segmentation | `FINAL_VISUALS/segmentation/segmentation_quality_examples.png` |
| MODERATE / SEVERE | **none exists** — no image in the dataset receives these grades; none was fabricated |

![Segmentation quality](FINAL_VISUALS/segmentation/segmentation_quality_examples.png)

*Figure 7. Real successes and failure modes (actual data).*

## 9. Interpretation
- With DAPI-only exports and the current rule, the dataset shows **almost no nuclear damage signal** relative to the
  untreated reference. That is a genuine (negative) finding, consistent with the lab's own report that hypothermic damage
  appears in PAMR/ZO-1.
- The absence of MODERATE/SEVERE is a property of these images and this rule. It does not show that the tissue is
  undamaged; damage may be in channels not exported.
- The pipeline's value now is triage and review: reproducible measurements, overlays, and a short list of candidates.
