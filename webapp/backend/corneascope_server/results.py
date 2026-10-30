"""Read-only access to the saved benchmark artifacts. Metrics are passed through verbatim from
``model_comparison_all.json`` / ``per_class_metrics_all.csv``; nothing is recomputed or filled in."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .ai import _corneascope, research_settings
from .config import AppConfig

DISPLAY_GROUPS = [
    ("dinov2_linear_svm", "DINOv2 linear SVM"),
    ("dinov2_rbf_svm", "DINOv2 RBF SVM"),
    ("dinov2_logistic_regression", "DINOv2 logistic regression"),
    ("hybrid_a_concat_pca_logistic", "Hybrid feature concatenation"),
    ("hybrid_b_oof_probability_fusion", "Hybrid probability fusion"),
    ("hybrid_c_oof_stacking", "Hybrid stacking"),
    ("majority_baseline", "Majority baseline"),
]
CLASSICAL = ("logistic_regression", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "hist_gradient_boosting",
             "numpy_logistic", "numpy_rbf_kernel_ridge")
EXTRA_FILES = (("ERRATUM_DUPLICATE_GROUPING.md", "Erratum: duplicate-cluster fold grouping"),)


def _label(model: str) -> str:
    named = dict(DISPLAY_GROUPS)
    if model in named:
        return named[model]
    return "Classical: " + model.replace("_", " ")


def benchmark_payload(config: AppConfig) -> dict[str, Any]:
    _, _, artifacts, _ = _corneascope()
    settings = research_settings(config)
    bench = artifacts.load_benchmark(settings)
    if bench is None:
        return {"available": False, "reason": "model_comparison_all.json not found in the campaign directory"}
    models = []
    for row in bench.ranked():
        name = row["model"]
        models.append({
            **row, "label": _label(name),
            "group": "classical" if name in CLASSICAL else ("baseline" if row["family"] == "baseline" else row["family"]),
            "fold_scores": bench.fold_scores(name),
            "per_class": bench.per_class_for(name),
            "confusion": bench.confusion.get(name),
        })
    camp = settings.campaign_dir
    export_dir = next((d for d in settings.bundle_dirs if (d / "config.json").is_file()), None)
    experiment = artifacts.read_json(export_dir / "config.json") if export_dir else None
    files = [{"name": name, "description": desc, "size": (camp / name).stat().st_size}
             for name, desc in (*artifacts.REPORT_FILES, *EXTRA_FILES) if (camp / name).is_file()]
    seen, unique = set(), []
    for f in files:
        if f["name"] not in seen:
            seen.add(f["name"]); unique.append(f)
    erratum = artifacts.read_text(camp / "ERRATUM_DUPLICATE_GROUPING.md")
    sel = bench.models[bench.selected]
    rbf = bench.models.get("dinov2_rbf_svm")
    return {
        "available": True,
        "source": f"{settings.rel(bench.source)}",
        "task": bench.task, "classes": bench.classes, "selection": bench.selection,
        "selected": bench.selected, "models": models, "incomplete": bench.incomplete,
        "availability": artifacts.candidate_availability(bench, settings),
        "experiment_config": experiment,
        "files": unique,
        "erratum_present": erratum is not None,
        "erratum_summary": _erratum_summary(erratum),
        "selected_vs_rbf": {
            "selected_mean": sel["outer_fold_macro_f1_mean"], "selected_sd": sel["outer_fold_macro_f1_sd"],
            "rbf_mean": rbf["outer_fold_macro_f1_mean"] if rbf else None,
            "rbf_sd": rbf["outer_fold_macro_f1_sd"] if rbf else None,
            "tie_margin": bench.selection.get("tie_margin"),
        },
    }


def _erratum_summary(text: str | None) -> str:
    if not text:
        return ""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip() and not p.strip().startswith("|")]
    plain = re.sub(r"^#+\s*", "", "\n\n".join(paragraphs[1:5]), flags=re.M)
    return plain.replace("**", "").replace("`", "")[:2000]


def report_file(config: AppConfig, name: str) -> Path:
    _, _, artifacts, _ = _corneascope()
    allowed = {n for n, _ in (*artifacts.REPORT_FILES, *EXTRA_FILES)}
    if name not in allowed:
        raise FileNotFoundError(name)
    path = research_settings(config).campaign_dir / name
    if not path.is_file():
        raise FileNotFoundError(name)
    return path
