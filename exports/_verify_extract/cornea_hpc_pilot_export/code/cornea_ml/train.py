"""Command-line task runners for the separate group pilot and severity task."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import os
import platform
import json
import pickle
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .data import audit_archive, iter_archive_images, open_image_record, validate_group_pilot_records, validate_severity_annotations, write_csv
from .embeddings import discover_checkpoints
from .evaluate import run_nested_cv
from .features import FEATURE_CONFIG, extract_features, feature_matrix
from .models import available_candidates


def _version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _new_run_dir(root: Path, resume: str | None = None, prefix: str = "pamr_group_pilot") -> Path:
    if resume:
        path = Path(resume).resolve()
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = root / f"{prefix}_{stamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=False, exist_ok=False)
    return path


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def train_group_pilot(
    archive_path: str | Path,
    project_root: str | Path,
    output_root: str | Path | None = None,
    *,
    seed: int = 42,
    outer_splits: int = 5,
    inner_splits: int = 3,
    resume: str | None = None,
) -> dict[str, Any]:
    archive_path = Path(archive_path).resolve()
    project_root = Path(project_root).resolve()
    output_root = Path(output_root).resolve() if output_root else project_root / "runs"
    audit_file = project_root / "reports" / "data_audit.json"
    archive_hash = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if not audit_file.exists():
        raise RuntimeError("Run scripts/audit_dataset.py before training; no data audit report exists.")
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    if audit.get("archive_sha256") != archive_hash:
        raise RuntimeError("The audit report is for a different archive. Re-run scripts/audit_dataset.py first.")
    records, unsafe, _ = iter_archive_images(archive_path)
    if unsafe:
        raise RuntimeError(f"Unsafe archive members were found; review reports/data_audit.json before training: {unsafe[:3]}")
    eligible, counts, validation_issues = validate_group_pilot_records(records)
    if validation_issues:
        raise RuntimeError("Pilot group validation failed: " + "; ".join(validation_issues))
    run_dir = _new_run_dir(output_root, resume)
    diagnostics_dir = run_dir / "diagnostics"
    labels = np.array([row["source_group"] for row in eligible], dtype=str)
    groups = np.array([row.get("duplicate_group", row["image_id"]) for row in eligible], dtype=str)
    sample_ids = [row["image_id"] for row in eligible]
    write_csv(run_dir / "training_manifest.csv", [
        {"image_id": row["image_id"], "relative_path": row["relative_path"], "target": row["source_group"], "marker": row["marker"], "sha256": row["sha256"], "duplicate_group": row.get("duplicate_group", ""), "format": row["format"], "width": row["width"], "height": row["height"], "frame_count": row["frame_count"], "representative_frame_policy": row["representative_frame_policy"]}
        for row in eligible
    ], ["image_id", "relative_path", "target", "marker", "sha256", "duplicate_group", "format", "width", "height", "frame_count", "representative_frame_policy"])
    feature_cache = run_dir / "features.npz"
    quality_path = run_dir / "feature_quality.csv"
    if resume and feature_cache.exists() and quality_path.exists():
        with np.load(feature_cache, allow_pickle=False) as cached:
            if cached["sample_ids"].tolist() != sample_ids or cached["y"].astype(str).tolist() != labels.tolist() or cached["groups"].astype(str).tolist() != groups.tolist():
                raise RuntimeError("Resume refused: cached feature rows do not match the current audited archive.")
            x = cached["x"].astype(float)
            feature_names = cached["feature_names"].tolist()
        with quality_path.open(newline="", encoding="utf-8-sig") as handle:
            quality_rows = list(csv.DictReader(handle))
    else:
        feature_dicts: list[dict[str, float]] = []
        quality_rows = []
        for row in eligible:
            diagnostic = diagnostics_dir / f"{row['image_id']}.png"
            image = open_image_record(archive_path, row)
            feature_row, quality = extract_features(image, diagnostic)
            feature_dicts.append(feature_row)
            quality_rows.append({"image_id": row["image_id"], "relative_path": row["relative_path"], **quality})
        x, feature_names = feature_matrix(feature_dicts)
        write_csv(quality_path, quality_rows, ["image_id", "relative_path", "segmentation_ok", "segmentation_method", "mask_occupancy", "feature_count", "diagnostic_path"])
        temp_cache = run_dir / "features.tmp.npz"
        np.savez_compressed(temp_cache, x=x, y=labels, groups=groups, feature_names=np.asarray(feature_names), sample_ids=np.asarray(sample_ids))
        temp_cache.replace(feature_cache)

    candidates, unavailable = available_candidates(seed)
    embedding_status = discover_checkpoints(project_root / "checkpoints")
    if not embedding_status["checkpoints"] or not embedding_status["torch_available"] or not embedding_status["transformers_available"]:
        reason = "No compatible local pretrained checkpoint and PyTorch/Transformers runtime are available; hybrid candidates were not evaluated."
    else:
        reason = "The current pilot command does not construct an embedding matrix; hybrid candidates are implemented as reusable primitives but were not evaluated in this run."
    for name in ("hybrid_a_handcrafted_plus_embedding", "hybrid_b_oof_probability_fusion", "hybrid_c_oof_stacking"):
        unavailable[name] = reason
    duplicate_class_conflicts: dict[str, list[str]] = {}
    by_group: dict[str, set[str]] = {}
    for group, label in zip(groups, labels):
        by_group.setdefault(group, set()).add(label)
    for group, group_labels in by_group.items():
        if len(group_labels) > 1:
            duplicate_class_conflicts[group] = sorted(group_labels)
    run_meta = {
        "archive": str(archive_path),
        "archive_sha256": archive_hash,
        "class_counts": dict(counts),
        "excluded_non_pamr_count": sum(r["marker"] != "PAMR" for r in records),
        "excluded_other_pamr_count": sum(r["marker"] == "PAMR" and r["source_group"] not in {"h7", "hm7", "m7"} for r in records),
        "duplicate_group_class_conflicts": duplicate_class_conflicts,
        "unavailable_requested_candidates": unavailable,
        "pretrained_embedding_discovery": embedding_status,
        "hybrid_candidates_not_evaluated": reason,
        "versions": {name: _version(name) for name in ("numpy", "Pillow", "scikit-learn", "torch", "transformers", "matplotlib")},
        "feature_names": feature_names,
        "feature_config": FEATURE_CONFIG,
        "segmentation_failure_count": sum(
            not (row["segmentation_ok"] if isinstance(row["segmentation_ok"], bool) else str(row["segmentation_ok"]).lower() == "true")
            for row in quality_rows
        ),
        "training_hardware": os.environ.get(
            "CORNEA_TRAINING_HARDWARE",
            f"{platform.node()} CPU; GPU availability should be verified separately",
        ),
    }
    result = run_nested_cv(
        x, labels, groups, candidates, run_dir,
        sample_ids=sample_ids, requested_splits=outer_splits,
        requested_inner_splits=inner_splits, seed=seed,
        resume=resume is not None, run_metadata=run_meta,
    )
    _write_json(run_dir / "unavailable_candidates.json", unavailable)
    manifest = json.loads((run_dir / "model_manifest.json").read_text(encoding="utf-8"))
    manifest["pretrained_embedding_discovery"] = run_meta["pretrained_embedding_discovery"]
    manifest["pretrained_embeddings_evaluated"] = False
    _write_json(run_dir / "model_manifest.json", manifest)
    return result


def train_severity_task(
    archive_path: str | Path,
    project_root: str | Path,
    annotation_csv: str | Path | None = None,
    *,
    marker: str = "PAMR",
    output_root: str | Path | None = None,
    seed: int = 42,
    outer_splits: int = 5,
    inner_splits: int = 3,
    resume: str | None = None,
) -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    archive_path = Path(archive_path).resolve()
    records, _, _ = iter_archive_images(archive_path)
    marker = "ZO-1" if marker.lower() in {"zo-1", "zo1"} else marker.upper()
    eligible = [row for row in records if row["marker"] == marker and not row["corrupt"]]
    ignored_records = [row for row in records if row not in eligible]
    issues: list[str] = []
    labels: dict[str, str] = {}
    if not eligible:
        issues.append(f"The archive has no valid {marker} images; marker-specific tasks cannot be pooled.")
    if not annotation_csv or not Path(annotation_csv).exists():
        issues.append("No expert-verified severity annotation file was provided.")
    else:
        labels, label_issues = validate_severity_annotations(annotation_csv, eligible, ignored_records=ignored_records)
        issues.extend(label_issues)
    label_key_field = "image_id"
    if annotation_csv and Path(annotation_csv).exists():
        with Path(annotation_csv).open(newline="", encoding="utf-8-sig") as handle:
            fieldnames = csv.DictReader(handle).fieldnames or []
        if "image_id" not in fieldnames and "relative_path" in fieldnames:
            label_key_field = "relative_path"
    class_counts = Counter(labels.values())
    group_counts_by_class = {
        cls: len({row.get("duplicate_group", row["image_id"]) for row in eligible
                  if labels.get(row[label_key_field]) == cls})
        for cls in ("Control", "Mild", "Moderate", "Severe")
    }
    if not issues and min(group_counts_by_class.values()) < 2:
        issues.append("At least two duplicate-separated groups per severity class are required for grouped cross-validation; found " + json.dumps(group_counts_by_class))
    supplemental_control_candidates = []
    audit_path = project_root / "reports" / "data_audit.json"
    if audit_path.exists():
        try:
            audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
            supplemental_control_candidates = audit_payload.get("workspace_source_inventory", {}).get("workspace_pamr_control_folder_candidates", [])
        except (OSError, json.JSONDecodeError):
            supplemental_control_candidates = []
    status = {
        "task": "four-class corneal endothelial damage severity grading",
        "marker": marker,
        "classes": ["Control", "Mild", "Moderate", "Severe"],
        "training_status": "blocked" if issues else "trained",
        "verified_labels": len(labels),
        "eligible_marker_image_count": len(eligible),
        "severity_class_counts": dict(class_counts),
        "duplicate_separated_group_counts": group_counts_by_class,
        "source_folder_group_counts": dict(Counter(row["source_group"] for row in eligible if row["source_group"])),
        "source_folder_groups_are_not_severity_labels": True,
        "archive_note": "The uploaded archive has an empty PAMR/Control directory. Separate extracted PAMR control candidates exist outside the archive and are not mixed into this marker-specific task without expert confirmation.",
        "supplemental_pamr_control_candidates_outside_archive": supplemental_control_candidates,
        "annotation_file": str(Path(annotation_csv).resolve()) if annotation_csv else "",
        "issues": issues,
        "required_next_step": "Experts must assign each relevant image exactly one verified Control/Mild/Moderate/Severe label and provide animal/cornea/field identifiers when available.",
    }
    if issues:
        status["required_next_step"] = "Provide verified PAMR severity labels for every eligible image, ensure all four classes have at least two duplicate-separated groups, and rerun scripts/train_severity.py. Do not convert h7/hm7/m7 group names into severity labels."
        path = project_root / "reports" / "severity_training_blocker.json"
        _write_json(path, status)
        return status

    target_labels = np.array([labels[row[label_key_field]] for row in eligible], dtype=str)
    groups = np.array([row.get("duplicate_group", row["image_id"]) for row in eligible], dtype=str)
    sample_ids = [row["image_id"] for row in eligible]
    output_root = Path(output_root).resolve() if output_root else project_root / "runs"
    run_dir = _new_run_dir(output_root, resume, prefix=f"severity_{marker.lower().replace('-', '')}")
    feature_dicts = []
    quality_rows = []
    for row in eligible:
        diagnostic = run_dir / "diagnostics" / f"{row['image_id']}.png"
        features, quality = extract_features(open_image_record(archive_path, row), diagnostic)
        feature_dicts.append(features)
        quality_rows.append({"image_id": row["image_id"], "relative_path": row["relative_path"], **quality})
    x, feature_names = feature_matrix(feature_dicts)
    write_csv(run_dir / "training_manifest.csv", [
        {"image_id": row["image_id"], "relative_path": row["relative_path"], "target": target_labels[i], "marker": marker, "sha256": row["sha256"], "duplicate_group": groups[i], "format": row["format"], "width": row["width"], "height": row["height"], "frame_count": row["frame_count"], "representative_frame_policy": row["representative_frame_policy"]}
        for i, row in enumerate(eligible)
    ], ["image_id", "relative_path", "target", "marker", "sha256", "duplicate_group", "format", "width", "height", "frame_count", "representative_frame_policy"])
    write_csv(run_dir / "feature_quality.csv", quality_rows, ["image_id", "relative_path", "segmentation_ok", "segmentation_method", "mask_occupancy", "feature_count", "diagnostic_path"])
    candidates, unavailable = available_candidates(seed)
    embedding_status = discover_checkpoints(project_root / "checkpoints")
    if not embedding_status["checkpoints"] or not embedding_status["torch_available"] or not embedding_status["transformers_available"]:
        hybrid_reason = "No compatible local pretrained checkpoint and PyTorch/Transformers runtime are available; hybrid candidates were not evaluated."
    else:
        hybrid_reason = "This severity command evaluates handcrafted candidates only; supply and enable embeddings to run hybrid candidates."
    for name in ("hybrid_a_handcrafted_plus_embedding", "hybrid_b_oof_probability_fusion", "hybrid_c_oof_stacking"):
        unavailable[name] = hybrid_reason
    run_meta = {
        "archive": str(archive_path),
        "marker": marker,
        "annotation_file": str(Path(annotation_csv).resolve()),
        "class_counts": dict(class_counts),
        "duplicate_separated_group_counts": group_counts_by_class,
        "biological_group_ids_available": False,
        "unavailable_candidates": unavailable,
        "pretrained_embedding_discovery": embedding_status,
        "feature_names": feature_names,
        "versions": {name: _version(name) for name in ("numpy", "Pillow", "scikit-learn", "torch", "transformers", "matplotlib")},
        "training_hardware": "local CPU unless run on a configured compute node",
    }
    result = run_nested_cv(
        x, target_labels, groups, candidates, run_dir,
        sample_ids=sample_ids, requested_splits=outer_splits,
        requested_inner_splits=inner_splits, seed=seed,
        resume=resume is not None, run_metadata=run_meta,
        task_name=f"{marker} four-class severity classification",
        target_definition=f"expert-verified image-level Control/Mild/Moderate/Severe labels for {marker} images only",
    )
    status["run_dir"] = result["run_dir"]
    status["selected_model"] = result["selected_model"]
    status["metrics_file"] = str(run_dir / "metrics.json")
    status["selected_pipeline"] = str(run_dir / "selected_pipeline.pkl")
    status["required_next_step"] = "Review the nested cross-validation results and limitations before using the marker-specific model for any further work."
    path = project_root / "reports" / "severity_training_status.json"
    _write_json(path, status)
    return status


def main_group(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the separate PAMR h7/hm7/m7 experimental-group pilot.")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--resume", help="existing run directory with a matching progress.json")
    args = parser.parse_args(argv)
    result = train_group_pilot(args.archive, args.project_root, args.output_root, seed=args.seed, outer_splits=args.outer_splits, inner_splits=args.inner_splits, resume=args.resume)
    print(json.dumps(result, indent=2))
    return 0


def main_severity(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate expert labels and train a marker-specific severity benchmark when supported.")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--annotations")
    parser.add_argument("--marker", choices=["PAMR", "ZO-1"], default="PAMR")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    parser.add_argument("--resume", help="existing severity run directory with a matching progress.json")
    args = parser.parse_args(argv)
    status = train_severity_task(args.archive, args.project_root, args.annotations, marker=args.marker, output_root=args.output_root, seed=args.seed, outer_splits=args.outer_splits, inner_splits=args.inner_splits, resume=args.resume)
    print(json.dumps(status, indent=2))
    return 0 if status["training_status"] == "trained" else 2
