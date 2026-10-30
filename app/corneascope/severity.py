"""Four-class severity model discovery and gating.

A severity predictor is enabled ONLY when a genuinely trained severity run exists whose manifest
declares a severity task, whose class map is exactly Control/Mild/Moderate/Severe, and whose model
file matches its recorded SHA-256. The three-group model is never used for severity.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import GROUP_CLASSES, SEVERITY_CLASSES
from .artifacts import read_csv, read_json, sha256_file
from .config import Settings, ensure_project_src_on_path

UNAVAILABLE_MESSAGE = ("Severity prediction unavailable — no verified expert-labelled four-class training dataset "
                       "or trained severity model is currently available.")


@dataclass
class SeverityCandidate:
    directory: Path
    valid: bool
    reasons: list[str] = field(default_factory=list)
    manifest: dict[str, Any] | None = None


def validate_severity_run(directory: Path) -> SeverityCandidate:
    directory = Path(directory)
    reasons: list[str] = []
    manifest = read_json(directory / "model_manifest.json")
    if manifest is None:
        return SeverityCandidate(directory, False, ["model_manifest.json missing"])
    task = f"{manifest.get('task', '')} {manifest.get('target_definition', '')}".lower()
    if "severity" not in task:
        reasons.append(f"manifest task is not a severity task: {manifest.get('task')!r}")
    classes = set((manifest.get("class_map") or {}).keys())
    if classes != set(SEVERITY_CLASSES):
        reasons.append(f"class map {sorted(classes)} is not exactly {list(SEVERITY_CLASSES)}")
    if classes & set(GROUP_CLASSES):
        reasons.append("class map contains experimental-group labels (h7/hm7/m7)")
    model_file = directory / manifest.get("model_file", "selected_pipeline.pkl")
    if not model_file.is_file():
        reasons.append(f"model file missing: {model_file.name}")
    elif not manifest.get("model_sha256"):
        reasons.append("manifest has no model_sha256 to verify")
    elif sha256_file(model_file) != manifest["model_sha256"]:
        reasons.append("model file SHA-256 does not match manifest")
    if not (directory / "feature_schema.json").is_file():
        reasons.append("feature_schema.json missing")
    if not (directory / "metrics.json").is_file():
        reasons.append("metrics.json (validation evidence) missing")
    training = read_csv(directory / "training_manifest.csv")
    labels = {row.get("target", "") for row in training}
    if not training:
        reasons.append("training_manifest.csv missing or empty")
    elif labels != set(SEVERITY_CLASSES):
        reasons.append(f"training manifest targets {sorted(labels)} are not the four severity classes")
    return SeverityCandidate(directory, not reasons, reasons, manifest)


def discover_severity_models(settings: Settings) -> list[SeverityCandidate]:
    seen, found = set(), []
    for pattern in settings.severity_model_globs:
        for directory in sorted(settings.project_root.glob(pattern)):
            if directory.is_dir() and directory.resolve() not in seen:
                seen.add(directory.resolve())
                found.append(validate_severity_run(directory))
    return found


def active_severity_model(settings: Settings) -> SeverityCandidate | None:
    valid = [c for c in discover_severity_models(settings) if c.valid]
    return valid[-1] if valid else None


class SeverityPredictor:
    """Uses the project's own cornea_ml.predict.predict_paths for a validated severity pipeline."""

    def __init__(self, settings: Settings, candidate: SeverityCandidate):
        if not candidate.valid:
            raise RuntimeError("Refusing to load an unvalidated severity model: " + "; ".join(candidate.reasons))
        ensure_project_src_on_path(settings)
        self.candidate = candidate

    def predict_paths(self, paths: list[Path]) -> list[dict[str, Any]]:
        from cornea_ml.predict import predict_paths
        model_file = self.candidate.directory / self.candidate.manifest.get("model_file", "selected_pipeline.pkl")
        with tempfile.TemporaryDirectory(prefix="corneascope_sev_") as tmp:
            rows = predict_paths(model_file, paths, Path(tmp) / "pred.csv")
        for row in rows:
            if row["predicted_label"] not in SEVERITY_CLASSES:
                raise RuntimeError(f"Severity model returned non-severity label {row['predicted_label']!r}")
        return rows
