# Nucleus dataset audit (summary for the review)

Full generated audit: [`datasets/Nucleus/reports/nucleus_dataset_audit.md`](../datasets/Nucleus/reports/nucleus_dataset_audit.md)
(regenerate: `python scripts/nucleus_audit.py`). Every number below comes from the manifests in `datasets/Nucleus/manifests/`.

## Inventory

| Quantity | Value | Source |
|---|---|---|
| Primary Nucleus files | 89 (Control 11, deekshaakka/H1 25, Hypo 8, Hypo+Met 16, MET 29) | `nucleus_image_manifest.csv` |
| Reference-only alternate exports | 42 (copies/re-renderings of H1, never modelled) | same |
| Unique primary images (SHA-256) | **81** | same |
| Exact-duplicate groups / pairs | 17 / 33 (all H1 `_MIP.jpg` files are byte-identical to the non-MIP export) | `nucleus_duplicate_audit.csv` |
| Suspected near-duplicate pairs | 21 (pHash ≤ 8 or dihedral correlation ≥ 0.92); 4 within-series re-acquisitions visually confirmed | same |
| Leakage groups (duplicate families) | 77 | `nucleus_group_manifest.csv` |
| Unique images by magnification | 63X 46, 40X 32, 10X 1, 20X 1, unknown 1 | summary JSON |
| MIP vs non-MIP | 9 H1 MIP files: 8 identical to a non-MIP export, 1 unique (`Image23_MIP`) | manifest |
| Standard-format images (condition pilot pool) | 60 in 56 leakage groups | summary JSON |
| Excluded | 25 H1 files (condition undocumented) + 4 non-standard exports (2 PNG crops, 1 RGB 2082×1410, 1 TIFF) | audit |
| **Verified severity labels** | **Control 0, Mild 0, Moderate 0, Severe 0** | `nucleus_label_manifest.csv` |
| Unlabelled unique images | 81 | same |
| Cornea (specimen) IDs recorded | 0 | same |

## Unit of analysis (hierarchy)

```
experiment (date)            e.g. Experiment-5: hypothermia 7 d, fixed 01-02-2026, imaged 02-02-2026
└─ condition arm             Control | Hypo | Hypo+2.5 mM Met | Hypo+5 mM Met | Met 2.5/5 mM | H1 (undocumented)
   └─ cornea (specimen)      1-3 per arm per the slide deck — NOT recorded per image
      └─ field (location)    one or more magnifications/zooms of the same region — NOT linked in metadata
         └─ acquisition      z-stack (CZI) → max projection JPG; Zeiss MIP CZI → byte-identical JPG
            └─ file          exact copies, alternate exports
```

- **Independent unit for inference about new corneas: the cornea.** It is not recorded, so the finest independence that
  can be enforced today is the duplicate/near-duplicate family (77 groups). Because each condition was imaged in its own
  session from 1-3 corneas, these families are **not** independent biological samples.
- **H1 series:** CZI metadata (`nucleus_czi_metadata.csv`) shows a single session, 2026-09-24 13:06-14:27. The 10X/20X/
  40X/63X files are fields from that session. They are not proven to be the same region, and they are not independent corneas.
- **MIP:** the H1 `_MIP.jpg` files are byte-identical to the corresponding z-stack exports, so they are the same observation.

## Physical scale (new)

| Objective | Pixel size (µm), H1 CZI | Zoom |
|---|---|---|
| 10X | 0.415 | 2 |
| 20X | 0.208 | 2 |
| 40X | 0.104, 0.208 | 1-2 |
| 63X | 0.066, 0.088, 0.132, 0.220, 0.242 | 0.5-2 |

The "63X" label therefore spans a 3.7× range in physical scale. Pixel-based nuclear size and texture are confounded by
zoom. The 7-day JPGs have no pixel-size metadata. Recommendation: obtain the CZI originals and resample to a fixed µm/px.
Until then, magnification-only and scale-sensitive features must be interpreted with caution. The benchmark includes a
magnification-only baseline to expose this confound.

## Confounds to state openly

- All 11 Controls are 40X, while treated arms are mostly 63X. In the condition pilot, magnification alone partly predicts condition.
- Each condition corresponds to one imaging session, so session effects (staining, laser and gain settings) are
  inseparable from condition.

## What unblocks training

Expert grades for the 81 unique images, imported with `scripts/nucleus_import_annotations.py`, with ≥ 2 (recommended ≥ 5)
independent groups per class, plus cornea IDs. The annotation pack is in `datasets/Nucleus/annotations/`.
