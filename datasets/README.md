# Datasets

Raw research data for the cornea project. Code never writes here.

| Folder | Contents |
|---|---|
| `archive/drive-download-20261026T090122Z-1-001.zip` | The original audited ZIP. Every model in `reports/` and `exports/` was trained from this file, read in place (it is never extracted by the pipeline). SHA-256 is recorded in `exports/.../model_manifest.json`. |
| `PAMR/` | Extracted PAMR images (Hypo, Hypo+Met, Met, mixed, and `PAMR control` candidates that are **not** in the archive). |
| `Nucleus/` | Extracted nucleus-stain images. These are **not** PAMR controls and are excluded from PAMR tasks. |
| `my ref/` | Reference material: original Zeiss `.czi` stacks, JPG exports and experiment notes. |

Notes:
- Folder names are unchanged from the original workspace, so the `relative_path` column in `manifests/workspace_image_inventory.csv` resolves against this folder.
- Folder names such as `h7`, `hm7`, `m7` are experimental source groups, **not** severity labels.
- There are no verified Control / Mild / Moderate / Severe image labels yet; experts add them in `manifests/severity_labels_template.csv` or the CorneaScope severity workspace.
- This is unpublished research data. Keep the GitHub repository private.
