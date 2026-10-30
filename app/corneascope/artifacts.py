"""Read-only loaders for the recorded research artifacts. Nothing here computes new metrics."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings

FAMILY_LABEL = {"handcrafted": "Handcrafted (classical)", "dinov2": "Frozen DINOv2", "hybrid": "Hybrid (handcrafted + DINOv2)", "baseline": "Baseline"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any | None:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_text(path: Path) -> str | None:
    path = Path(path)
    return path.read_text(encoding="utf-8") if path.is_file() else None


# ------------------------------------------------------------------ benchmark

@dataclass
class Benchmark:
    """Model comparison exactly as recorded in model_comparison_all.json."""

    source: Path
    task: str
    classes: list[str]
    selection: dict[str, Any]
    models: dict[str, dict[str, Any]]
    confusion: dict[str, dict[str, Any]]
    paired: dict[str, dict[str, Any]]
    incomplete: list[dict[str, Any]]
    per_class: list[dict[str, str]]

    @property
    def selected(self) -> str:
        return self.selection["selected_model"]

    def ranked(self) -> list[dict[str, Any]]:
        return sorted(self.models.values(), key=lambda r: r["rank_by_mean_outer_macro_f1"])

    def fold_scores(self, model: str) -> list[float]:
        row = self.models[model]
        return [row[f"fold{k}_macro_f1"] for k in range(1, 6) if f"fold{k}_macro_f1" in row]

    def per_class_for(self, model: str) -> list[dict[str, str]]:
        return [r for r in self.per_class if r["model"] == model]


def load_benchmark(settings: Settings) -> Benchmark | None:
    payload = read_json(settings.campaign_dir / "model_comparison_all.json")
    if not payload:
        return None
    return Benchmark(
        source=settings.campaign_dir / "model_comparison_all.json",
        task=payload["task"], classes=list(payload["classes"]), selection=payload["selection"],
        models=payload["models"], confusion=payload["confusion_matrices"],
        paired=payload.get("paired_fold_comparison_vs_logistic_regression", {}),
        incomplete=payload.get("incomplete", []),
        per_class=read_csv(settings.campaign_dir / "per_class_metrics_all.csv"),
    )


EXPECTED_CANDIDATES = (
    "logistic_regression", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "hist_gradient_boosting",
    "numpy_logistic", "numpy_rbf_kernel_ridge", "majority_baseline", "xgboost",
    "dinov2_logistic_regression", "dinov2_linear_svm", "dinov2_rbf_svm",
    "hybrid_a_concat_pca_logistic", "hybrid_b_oof_probability_fusion", "hybrid_c_oof_stacking",
)


def candidate_availability(benchmark: Benchmark | None, settings: Settings) -> list[dict[str, str]]:
    """Which requested candidates have recorded scores; never fills missing values."""
    unavailable = {}
    classical_run = settings.campaign_dir / "hpc_results" / "pamr_group_pilot_20261026T105659Z_83b5f61b"
    recorded = read_json(classical_run / "unavailable_candidates.json") or {}
    for name, reason in recorded.items():
        if not name.startswith("hybrid_"):
            unavailable[name] = reason
    rows = []
    for name in EXPECTED_CANDIDATES:
        if benchmark and name in benchmark.models:
            rows.append({"model": name, "status": "evaluated", "note": ""})
        elif benchmark and any(r.get("model") == name for r in benchmark.incomplete):
            rows.append({"model": name, "status": "failed / incomplete", "note": "no complete outer-fold score recorded"})
        else:
            rows.append({"model": name, "status": "not evaluated", "note": unavailable.get(name, "no record in the comparison artifact")})
    return rows


# ------------------------------------------------------------------ dataset

def load_audit(settings: Settings) -> dict[str, Any] | None:
    return read_json(settings.audit_json)


def duplicate_split_check(settings: Settings, audit: dict[str, Any] | None, split_csv: Path, training_manifest: Path) -> list[dict[str, Any]]:
    """For each audited duplicate cluster, report which outer test folds its members were assigned to."""
    if not audit:
        return []
    by_path = {r["relative_path"]: r["image_id"] for r in read_csv(training_manifest)}
    fold_of = {r["sample_id"]: r["outer_test_fold"] for r in read_csv(split_csv)}
    results = []
    for cluster, members in audit.get("duplicate_groups", {}).items():
        rows = [{"relative_path": m, "image_id": by_path.get(m, ""), "outer_test_fold": fold_of.get(by_path.get(m, ""), "")} for m in members]
        folds = {r["outer_test_fold"] for r in rows if r["outer_test_fold"]}
        results.append({"cluster": cluster, "members": rows, "split_across_folds": len(folds) > 1})
    return results


# ------------------------------------------------------------------ integrity

def verify_sha256sums(directory: Path, sums_name: str = "SHA256SUMS.txt") -> dict[str, Any]:
    """Check every entry of a SHA256SUMS file. Returns counts and per-file status."""
    sums = Path(directory) / sums_name
    if not sums.is_file():
        return {"present": False, "checked": 0, "ok": 0, "failures": [], "missing": []}
    failures, missing, ok = [], [], 0
    lines = [ln for ln in sums.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for line in lines:
        digest, name = line.split(maxsplit=1)
        name = name.lstrip("*").strip()
        target = Path(directory) / name
        if not target.is_file():
            missing.append(name)
        elif sha256_file(target) != digest:
            failures.append(name)
        else:
            ok += 1
    return {"present": True, "checked": len(lines), "ok": ok, "failures": failures, "missing": missing}


def export_status(settings: Settings) -> dict[str, Any]:
    """Recorded vs actual SHA-256 of the export ZIP (never claims success if absent)."""
    zip_path = settings.export_zip
    record = zip_path.with_name(zip_path.name + ".sha256")
    status: dict[str, Any] = {"zip_present": zip_path.is_file(), "sha_record_present": record.is_file()}
    if status["zip_present"]:
        status["bytes"] = zip_path.stat().st_size
        status["actual_sha256"] = sha256_file(zip_path)
    if status["sha_record_present"]:
        status["recorded_sha256"] = record.read_text(encoding="utf-8").split()[0]
    status["verified"] = bool(status.get("actual_sha256") and status.get("actual_sha256") == status.get("recorded_sha256"))
    return status


# ------------------------------------------------------------------ status timeline

def research_timeline(settings: Settings, benchmark: Benchmark | None) -> list[dict[str, str]]:
    camp = settings.campaign_dir
    dinov2_status = read_json(camp / "hpc_results" / "dinov2_hybrid_20261026_e78cb0" / "status.json") or {}
    stages = dinov2_status.get("stages", {})
    has = lambda name: bool(benchmark and any(r["family"] == name for r in benchmark.models.values()))
    export = settings.export_zip.is_file() and (camp / "LOCAL_VERIFICATION.md").is_file()
    blocker = read_json(settings.severity_blocker) or {}
    gpu_issue = (camp / "HPC_GPU_ISSUE.md").is_file()
    erratum = (camp / "ERRATUM_DUPLICATE_GROUPING.md").is_file()
    return [
        {"step": "Classical benchmark completed", "state": "done" if has("handcrafted") else "missing",
         "evidence": "9 candidates × 5 grouped outer folds (pamr_group_pilot_20261026T105659Z_83b5f61b)"},
        {"step": "Frozen DINOv2 embeddings evaluated", "state": "done" if stages.get("embedding_extraction") and has("dinov2") else "missing",
         "evidence": f"checkpoint verification: {stages.get('checkpoint_verification', 'n/a')}; extraction errors: {dinov2_status.get('extraction_error_count', 'n/a')}"},
        {"step": "Hybrid alternatives evaluated", "state": "done" if has("hybrid") else "missing",
         "evidence": "Hybrid A concat/PCA, Hybrid B probability fusion, Hybrid C stacking"},
        {"step": "Selected model exported and verified", "state": "done" if export else "missing",
         "evidence": "export ZIP + LOCAL_VERIFICATION.md (fresh-process load and prediction)"},
        {"step": "Duplicate-cluster fold grouping", "state": "issue" if erratum else "done",
         "evidence": "3 audited duplicate pairs were split across outer folds; corrected re-run pending (erratum)" if erratum else "no erratum recorded"},
        {"step": "Four-class severity classifier", "state": "blocked" if blocker.get("training_status") != "trained" else "done",
         "evidence": f"verified severity labels: {blocker.get('verified_labels', 0)} of {blocker.get('eligible_marker_image_count', '?')} eligible PAMR images"},
        {"step": "HPC GPU execution", "state": "issue" if gpu_issue else "unknown",
         "evidence": "NVIDIA driver/library mismatch on sit-gpu (580.173.02 kernel module vs 580.178 NVML); CPU-only runs"},
    ]


REPORT_FILES = (
    ("RESULTS_FOR_PROFESSOR.md", "Results summary for the professor"),
    ("ERRATUM_DUPLICATE_GROUPING.md", "Erratum: duplicate-cluster fold grouping"),
    ("MODEL_CARD.md", "Model card (selected model)"),
    ("HPC_GPU_ISSUE.md", "HPC GPU issue for the administrator"),
    ("LOCAL_VERIFICATION.md", "Local download and model-loading verification"),
    ("model_comparison_all.csv", "Model comparison (CSV)"),
    ("model_comparison_all.json", "Model comparison (JSON)"),
    ("per_class_metrics_all.csv", "Per-class metrics (CSV)"),
    ("model_comparison_all.png", "Model comparison plot (PNG)"),
    ("confusion_matrices.png", "Confusion matrices (PNG)"),
    ("SHA256SUMS.txt", "SHA-256 manifest of campaign reports"),
    ("reproduce_dinov2_hybrid.sh", "Reproducibility script"),
)
