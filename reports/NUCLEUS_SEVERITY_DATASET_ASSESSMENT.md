# Nucleus dataset: suitability for severity assessment (2026-11-06)

Numbers come from `datasets/Nucleus/manifests/*`, `reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv` and
`reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json`.

## Inventory
- 89 primary files → **81 unique** originals (SHA-256). 17 exact-duplicate groups, 21 suspected near-duplicate pairs,
  77 duplicate families. 42 alternate exports are reference only.
- Unique images by magnification: 63X 46, 40X 32, 10X 1, 20X 1, unknown 1.
- Conditions (context only, never used as grades): Control 11, H1 (undocumented) 17, Hypo 8, Hypo+Met 16, Met 29.
- Expert severity labels: **0**. Cornea IDs: **0**.

## Channel identity (measured)
All standard exports are 3-channel images with signal in **blue only**: mean R/G ≈ 0.3-2.5 and 99th percentile R/G ≤ 20,
against B p99 75-242 (JPEG noise only in R/G). The slide deck documents DAPI with Texas red and ZO-1 staining, but these
exports carry **only the DAPI nuclear channel**. Junction and actin channels exist in the CZI originals and the separate
PAMR dataset, not here.

## Physical calibration
- **H1 series (17 unique):** CZI metadata gives pixel size. "63X" spans 0.066-0.242 µm/px (zoom 0.5-2.0); "40X" spans
  0.104-0.208. A single session: 2026-09-24, 13:06-14:27.
- **7-day series and Controls (64 unique):** JPG only. **No pixel size**, so density is not calibrated.
- Calibrated nuclear density (H1): fields with ≥ 80 nuclei give about **3,300-5,500 nuclei/mm²** (e.g. 63X_1 4227, 63X_3 5490,
  63X_8 5051, 63X_9 4444, 20X 4735). Small fields (20-60 nuclei) are inflated by edge effects (up to 6,588). One 40X field
  gives 1,615, probably from focus or segmentation rather than cell loss. Density is reported, not graded.

## Segmentability (verified visually on 40X, 63X and high-zoom 63X overlays)
- Individual nuclei **can** be segmented at 40X and 63X, including coarse-chromatin nuclei, after scale-adaptive smoothing.
  Residual errors: some touching pairs merge, some kidney-shaped or very textured nuclei are split in two, and very dim
  out-of-plane nuclei are missed. Overlays for every image: `reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/overlays/`.
- **Cell boundaries are not visible.** Cell area, cell-area CV and hexagonality cannot be measured.
- **Junctions are not visible** (no ZO-1/actin channel in these exports).
- **Cell-free regions:** measurable only as nucleus-free gaps inside the tissue hull. Out-of-focus areas (tilted tissue)
  can mimic gaps.
- **MIP:** the H1 `_MIP.jpg` files are byte-identical to the z-stack exports, so they count as one observation.

## Suitability per image (rubric 1.0)

| Outcome | Images | Reason |
|---|---|---|
| Gradable | 77 | ≥ 15 nuclei, standard export |
| INSUFFICIENT_EVIDENCE | 4 | non-standard exports (2 PNG crops, 1 RGB 2082×1410 export, 1 TIFF) |

## Median measurements by condition (gradable images)

| Condition | n | nuclei/field | spacing index | spacing CV | gap fraction | nuclear area CV | irregular | condensed | fragments/nucleus |
|---|---|---|---|---|---|---|---|---|---|
| Control (reference) | 11 | 124 | 1.394 | 0.277 | 0.000 | 0.414 | 0.206 | 0.000 | 0.145 |
| Hypo | 7 | 52 | 1.308 | 0.152 | 0.000 | 0.306 | 0.022 | 0.000 | 0.049 |
| Hypo+Met | 14 | 75 | 1.320 | 0.211 | 0.000 | 0.338 | 0.047 | 0.000 | 0.032 |
| Met | 28 | 68 | 1.318 | 0.190 | 0.000 | 0.388 | 0.136 | 0.000 | 0.078 |
| H1 | 17 | 77 | 1.141 | 0.261 | 0.000 | 0.415 | 0.071 | 0.000 | 0.028 |

**Interpretation.** The treated 7-day groups show **no** nuclear signs of damage relative to the untreated reference: no
wider spacing, no gaps, no condensation, and *less* irregularity and fragmentation. That pattern most likely reflects
acquisition differences (the reference is all 40X from one session, the treated groups mostly 63X) rather than healthier
tissue. It agrees with the lab's own findings (Thanuja 2021; the slide deck): hypothermic damage shows mainly in PAMR/ZO-1
junctions, not in nuclear morphology at 7 days.

## Conclusion
The DAPI exports support **nuclear** measurements (spacing, gaps, pleomorphism, irregularity, condensation,
fragmentation). They support calibrated density only for the H1 series. They do **not** support cell-border or junction
criteria. A four-class severity grade from these images is therefore a provisional research construct. With the current
data it yields almost exclusively CONTROL, which honestly reflects how little severity signal nuclear morphology carries
here. To grade severity as the lab defines it, the **junction channels (ZO-1 / PAMR) of the same fields** and expert
grades are needed.
