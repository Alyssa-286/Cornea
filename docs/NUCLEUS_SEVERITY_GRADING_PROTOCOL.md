# Nucleus severity grading protocol (research demonstration, rubric `nucleus-provisional-rubric-1.0`)

**Status: PROVISIONAL.** This is not a clinically validated diagnostic standard. Its cut-offs are **project-specific**.
Every grade it produces needs independent expert review. Implementation: `src/cornea_ml/nucleus/severity_rules.py`.
Batch run: `scripts/nucleus_provisional_grading.py`. API: `POST /api/nucleus/severity/provisional`. Evidence:
`reports/NUCLEUS_SEVERITY_LITERATURE_REVIEW.md`.

## 1. What can and cannot be measured

| Feature | From our DAPI exports? | Requirement | Used for the grade? |
|---|---|---|---|
| Nuclear count density (nuclei/mm²) ≈ ECD surrogate (Hoechst-based ECD used ex vivo, Ninotta 2026) | Yes, **only where pixel size is known** (H1 series via CZI: 17/81 images) | Calibrated pixel size | **No:** reported with the JCS band for information (human clinical thresholds; one series only) |
| Spacing index = median nearest-neighbour distance / nuclear diameter (cell loss and enlargement surrogate) | Yes, **scale-free** | ≥ 15 resolved nuclei | Yes |
| Spacing CV (spatial disorder; polymegathism proxy) | Yes, scale-free | ≥ 15 nuclei | Yes |
| Nucleus-free gap fraction (cell-free regions; Descemet's-exposure analogue) | Yes, inside the nuclear convex hull | ≥ 15 nuclei | Yes |
| Nuclear area CV (nuclear pleomorphism) | Yes | ≥ 15 nuclei | Yes |
| Irregular nuclei (solidity < 0.85) | Yes | resolved nuclei | Yes |
| Condensed nuclei (< 0.5 × median area and > 1.5 × median intensity; pyknosis) | Yes | resolved nuclei | Yes |
| DAPI fragments per nucleus (8-25% of nuclear area; fragmentation) | Yes | resolved nuclei | Yes |
| Cell area, cell area CV, hexagonality, Xin-Value | **No** | Cell-border stain (ZO-1, actin, alizarin) or specular image | Not measurable |
| Junction integrity (ZO-1 / PAMR) | **No** | Junction channel | Not measurable |
| Descemet's membrane exposure | **No** (gaps are only an analogue) | Histology / SEM / border stain | Not measurable |
| Viability (live vs dead) | **No** | Calcein / EthD / viability dyes | Not measurable |

## 2. Reference distribution

The project has no expert-confirmed healthy images. The documented **untreated control** series (11 images) serves as
the **reference distribution** for each indicator. This does **not** mean those images are graded CONTROL: each reference
image is graded against the other 10 (leave-one-out) and can come out MILD or worse. Robust statistics are used:
median and 1.4826 × MAD. The robust SD has a floor of 10% of the median, or 0.01 for gaps and 0.02 for condensed and
fragment fractions, so near-zero spreads cannot inflate z.

**Known confound:** all reference images are 40X from one session, while most treated images are 63X from other
sessions. The indicators are scale-free ratios, which reduces but does not remove acquisition effects (resolution,
staining, focus depth).

## 3. Grading rule (PROJECT-SPECIFIC)

1. Segment nuclei: background subtraction → √ intensity → Otsu → closing and hole filling at the estimated nuclear
   scale → distance-transform watershed. The scale is estimated per image (area-weighted, capped by distance-transform
   peaks), so 40X and high-zoom 63X are both handled.
2. For each indicator: robust z versus the reference, oriented so that larger is worse. z > 2 scores 1 point; z > 4
   scores 2 points.
3. Sum the points (maximum 14): **0-1 CONTROL · 2-4 MILD · 5-7 MODERATE · ≥ 8 SEVERE.**
4. Confidence = 0.35 + 0.15 × distance (in points) to the nearest grade boundary, capped at 0.9. It is capped at 0.45
   when fewer than 30 nuclei are measured, and at 0.3 when the image is insufficient (candidate grade only).
5. Grade likelihoods shown in the app are a smoothed version of the point cut-offs. They are **not calibrated
   probabilities**.

## 4. Insufficient evidence

`INSUFFICIENT_EVIDENCE` is assigned, with the best candidate grade still recorded, when:
- the file is a non-standard export (crop, different format or bit depth);
- fewer than 15 nuclei are segmented;
- the median nuclear area is below 40 px (nuclei too small to resolve shape);
- the image cannot be decoded.

## 5. Conflicting indicators

- Indicators are additive. One extreme indicator (2 points) gives at most MILD; MODERATE needs several abnormal
  indicators together. This guards against single-measurement artefacts (focus, a segmentation error).
- Calibrated density never overrides the morphology grade, because of the species, protocol and calibration-coverage
  limits above. A JCS band worse than "Normal" is flagged in the rationale for expert attention.
- If an expert grade exists it always wins. Disagreements are recorded in the annotation workbook
  (`reason_if_disagrees_with_candidate`).

## 6. Mapping to published scales (for discussion, not equivalence)

| Our grade | Nearest published analogue | Caveat |
|---|---|---|
| CONTROL | JCS "Normal"; CEE grade I | Our grade is relative to the untreated reference, not an absolute density |
| MILD | JCS grade 1; CEE II; Shimazaki "mild" histological damage | Cut-offs proposed by this project |
| MODERATE | JCS grade 2; CEE III | Proposed |
| SEVERE | JCS grades 3-4; CEE IV-V | Proposed; no example observed in this dataset |

## 7. Required validation before any stronger claim

Expert grades (`datasets/Nucleus/annotations/nucleus_expert_annotation_sheet.xlsx`); agreement statistics
(quadratic-weighted κ, confusion matrix) between the rule and the expert; a second grader; cornea IDs; junction-channel
images from the same fields; CZI originals (pixel size) for all series.
