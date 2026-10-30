# Cornea data audit

- Archive: `drive-download-20261026T090122Z-1-001.zip`
- Images inventoried: 75 (0 corrupt)
- Formats: GIF: 1, JPEG: 74
- Dimensions: 1024x1024: 74, 2082x1410: 1
- Group folders: h7: 15, hm7: 14, m7: 35
- Nested ZIP images: 11
- Animated files: PAMR/Hypo/7 day hypo/40x/m7/PAMR_MET7_40X_7.gif (14 frames)
- Exact duplicate pairs: 1; perceptual pairs (Hamming <= 4): 3
- Unsafe members: 0; corrupt files: 0
- Empty directories: Microtubules, Nucleus/1day hypothermia, Nucleus/3days hypothermia, Nucleus/7days hypothermia, Nucleus/Control/63x, PAMR/Control, PAMR/Hypo/1 day hypo, PAMR/Hypo/3 day hypo, ZO-1
- Missing expected categories: PAMR/Control, ZO-1, Microtubules, PAMR/Hypo/1 day hypo, PAMR/Hypo/3 day hypo, Nucleus/1day hypothermia, Nucleus/3days hypothermia, Nucleus/7days hypothermia

## Severity task blocker

No verified per-image Control/Mild/Moderate/Severe labels were found. The accompanying PPTX contains experimental notes but no image-level four-class annotation schema. Severity model fitting is blocked until experts complete the template.

## Exploratory pilot

Eligible PAMR folder-group samples only: h7=15, hm7=14, m7=35. Nucleus images are excluded. This pilot does not grade damage severity.

## Other workspace files

The workspace also contains 198 extracted raster files and 25 CZI files; see `manifests/workspace_image_inventory.csv`. Those files are not mixed into the ZIP pilot. CZI pixel dimensions could not be read because no decoder is installed; their paths, sizes, hashes, and decoder limitation are recorded.
A separate extracted folder `PAMR/PAMR control` contains 8 raster control candidates outside the uploaded ZIP. They are not used by this archive-based model run and need expert confirmation/annotation before joining the severity task.

## Artifacts

- `manifests/images.csv` — image metadata and hashes
- `manifests/severity_labels_template.csv` — blank expert annotation fields
- `reports/contact_sheet.jpg` — first-frame contact sheet
- `reports/data_audit.json` — full machine-readable audit
