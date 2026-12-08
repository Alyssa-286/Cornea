"""Nucleus (DAPI) microscopy module: audit, augmentation, features, benchmark and export.

This package is independent of the PAMR pipeline. It never reads PAMR, ZO-1 or other marker images
and never loads the PAMR h7/hm7/m7 model.
"""

from __future__ import annotations

from pathlib import Path

SEVERITY_CLASSES = ("Control", "Mild", "Moderate", "Severe")  # ordered: Control < Mild < Moderate < Severe
CONDITION_CLASSES = ("Control", "Hypo", "Hypo+Met", "Met")      # nominal experimental conditions, NOT severity

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASETS = PROJECT_ROOT / "datasets"
NUCLEUS_ROOT = DATASETS / "Nucleus"
ARCHIVE = DATASETS / "archive" / "drive-download-20261026T090122Z-1-001.zip"

CONDITION_NOTICE = (
    "Exploratory experimental-condition pilot (Control / Hypo / Hypo+Met / Met, 7-day series). "
    "It predicts resemblance to an experimental condition group. It is NOT a damage-severity grade, "
    "not validated across independent corneas, and not a clinical assessment."
)
SEVERITY_BLOCKED_NOTICE = (
    "Four-class Nucleus severity (Control / Mild / Moderate / Severe) is not available: no expert-verified "
    "severity labels exist yet. Predictions are disabled until labels are supplied and a leakage-safe "
    "evaluation passes."
)
