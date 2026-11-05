# Nucleus severity annotation instructions

Goal: an expert grade of corneal endothelial damage for each **unique** Nucleus image, on the ordered scale
`Control < Mild < Moderate < Severe`.

1. Use `nucleus_labels.csv` (one row per unique image; duplicates are already removed) or CorneaScope -> Nucleus Analysis -> 8 · Annotation.
2. Fill `severity_label` with exactly one of `Control`, `Mild`, `Moderate`, `Severe`, plus `annotator` and `annotation_date` (YYYY-MM-DD).
   Rows without annotator and date are **not** counted as verified.
3. Do **not** derive the grade from the `condition` column, the filename or a model output. `condition_hint` on Control rows only flags
   untreated control corneas as candidates; an expert must still confirm them.
4. Fill `specimen_id` (cornea) whenever known - it allows specimen-level validation, which is currently impossible.
5. Optional: `confidence` (low/medium/high) and `notes` (criteria used, e.g. nuclear size variation, pyknosis, fragmentation, density loss).
6. Write down the grading criteria once and apply them consistently; ideally two experts grade independently and disagreements are adjudicated.

Training unblocks when every class has at least 2 (recommended 5+) independent groups:
`python scripts/nucleus_augment.py` then `python scripts/nucleus_benchmark.py --task severity`.
