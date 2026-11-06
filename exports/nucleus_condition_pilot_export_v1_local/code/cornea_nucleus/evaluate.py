"""Nested, group-aware cross-validation and durable experiment outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import platform
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .features import FEATURE_CONFIG
from .models import CandidateSpec


def _json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _csv_dump(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    values = []
    for cls in classes:
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        values.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(values)) if values else 0.0


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray, classes: list[str]) -> dict[str, Any]:
    n = len(y_true)
    confusion = np.zeros((len(classes), len(classes)), dtype=int)
    for actual, predicted in zip(y_true, y_pred):
        confusion[classes.index(actual), classes.index(predicted)] += 1
    per_class: dict[str, Any] = {}
    f1s, recalls = [], []
    for i, cls in enumerate(classes):
        tp = int(confusion[i, i])
        fn = int(confusion[i].sum() - tp)
        fp = int(confusion[:, i].sum() - tp)
        tn = int(confusion.sum() - tp - fn - fp)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-15)
        specificity = tn / max(tn + fp, 1)
        per_class[cls] = {"precision": precision, "recall": recall, "f1": f1, "specificity": specificity, "support": int(confusion[i].sum())}
        f1s.append(f1)
        recalls.append(recall)
    # Multiclass Matthews correlation coefficient.
    t_sum = confusion.sum(axis=1).astype(float)
    p_sum = confusion.sum(axis=0).astype(float)
    c = float(np.trace(confusion))
    s = float(confusion.sum())
    denom = math.sqrt(max((s * s - float(p_sum @ p_sum)) * (s * s - float(t_sum @ t_sum)), 0.0))
    mcc = (c * s - float(p_sum @ t_sum)) / denom if denom else 0.0
    clipped = np.clip(probabilities, 1e-12, 1.0)
    true_indices = np.array([classes.index(v) for v in y_true], dtype=int)
    log_loss = float(-np.mean(np.log(clipped[np.arange(n), true_indices]))) if n else 0.0
    one_hot = np.eye(len(classes))[true_indices]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))) if n else 0.0

    aucs = {}
    for j, cls in enumerate(classes):
        truth = (y_true == cls).astype(int)
        positives, negatives = int(truth.sum()), int((1 - truth).sum())
        if not positives or not negatives:
            continue
        scores = probabilities[:, j]
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=float)
        i = 0
        while i < len(order):
            k = i + 1
            while k < len(order) and scores[order[k]] == scores[order[i]]:
                k += 1
            ranks[order[i:k]] = (i + 1 + k) / 2
            i = k
        aucs[cls] = float((ranks[truth == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))
    return {
        "n": int(n),
        "accuracy": float(np.mean(y_true == y_pred)) if n else 0.0,
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "mcc": float(mcc),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "confusion_matrix_labels": classes,
        "macro_ovr_roc_auc": float(np.mean(list(aucs.values()))) if len(aucs) == len(classes) else None,
        "per_class_roc_auc": aucs,
        "log_loss": log_loss,
        "multiclass_brier_score": brier,
        "calibration_note": "Probabilities are estimator-native; no post-hoc calibration was fit because fold sample counts are small.",
    }


def stratified_group_folds(y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Greedy class-balanced folds that keep each group in one fold."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    classes = np.unique(y)
    group_members: dict[str, list[int]] = defaultdict(list)
    for idx, group in enumerate(groups):
        group_members[str(group)].append(idx)
    vectors = {}
    for group, idxs in group_members.items():
        vectors[group] = np.array([np.sum(y[idxs] == cls) for cls in classes], dtype=float)
    rng = np.random.default_rng(seed)
    jitter = {group: float(rng.random()) for group in group_members}
    ordered = sorted(
        group_members,
        key=lambda g: (-float(vectors[g].max()), -float(vectors[g].sum()), jitter[g]),
    )
    fold_counts = np.zeros((n_splits, len(classes)), dtype=float)
    fold_groups: list[list[str]] = [[] for _ in range(n_splits)]
    total = np.array([np.sum(y == cls) for cls in classes], dtype=float)
    target = total / n_splits
    target_size = len(y) / n_splits
    for group in ordered:
        vector = vectors[group]
        costs = []
        for fold in range(n_splits):
            proposed = fold_counts.copy()
            proposed[fold] += vector
            class_cost = float(np.sum(((proposed - target[None, :]) ** 2) / np.maximum(target[None, :], 1.0)))
            sizes = proposed.sum(axis=1)
            size_cost = float(np.sum((sizes - target_size) ** 2) / max(target_size, 1.0))
            costs.append(class_cost + 0.2 * size_cost + 1e-9 * (len(fold_groups[fold]) + jitter[group]))
        chosen = int(np.argmin(costs))
        fold_groups[chosen].append(group)
        fold_counts[chosen] += vector
    folds = []
    all_indices = np.arange(len(y))
    for group_names in fold_groups:
        test = np.array(sorted(idx for group in group_names for idx in group_members[group]), dtype=int)
        train = np.setdiff1d(all_indices, test, assume_unique=True)
        folds.append((train, test))
    return folds


def _group_class_support(y: np.ndarray, groups: np.ndarray) -> int:
    return min(len({str(groups[i]) for i in range(len(y)) if y[i] == cls}) for cls in np.unique(y))


def _align_probabilities(model: Any, x: np.ndarray, classes: list[str]) -> np.ndarray:
    raw = model.predict_proba(x)
    result = np.zeros((len(x), len(classes)), dtype=float)
    for j, cls in enumerate(model.classes_):
        result[:, classes.index(str(cls))] = raw[:, j]
    row_sum = result.sum(axis=1, keepdims=True)
    return result / np.maximum(row_sum, 1e-12)


def _parameter_key(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def run_nested_cv(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    candidates: list[CandidateSpec],
    run_dir: str | Path,
    *,
    sample_ids: list[str] | None = None,
    requested_splits: int = 5,
    requested_inner_splits: int = 3,
    seed: int = 42,
    resume: bool = False,
    run_metadata: dict[str, Any] | None = None,
    task_name: str = "PAMR experimental-group folder classification pilot",
    target_definition: str = "source folder category h7, hm7, or m7; not four-class severity",
) -> dict[str, Any]:
    """Run nested CV, saving complete candidate/fold units atomically for resume."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    x, y, groups = np.asarray(x, float), np.asarray(y).astype(str), np.asarray(groups).astype(str)
    classes = sorted(np.unique(y).tolist())
    class_support = Counter(y.tolist())
    group_support = _group_class_support(y, groups)
    outer_splits = min(requested_splits, min(class_support.values()), group_support)
    if outer_splits < 2:
        raise ValueError(f"At least two groups per class are required; found {group_support}.")
    outer_folds = stratified_group_folds(y, groups, outer_splits, seed)
    x_hash = hashlib.sha256(np.nan_to_num(x, nan=-999.0).tobytes()).hexdigest()
    fingerprint = hashlib.sha256((x_hash + "|" + "|".join(y.tolist()) + "|" + "|".join(groups.tolist())).encode()).hexdigest()
    config = {"requested_splits": requested_splits, "actual_outer_splits": outer_splits, "requested_inner_splits": requested_inner_splits, "seed": seed, "classes": classes}
    progress_path = run_dir / "progress.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if not resume:
            raise FileExistsError(f"Run progress already exists; pass resume=True to continue: {progress_path}")
        if progress.get("fingerprint") != fingerprint or progress.get("config") != config:
            raise ValueError("Resume refused: input data, labels, groups, seed or fold configuration differs from the saved run.")
    else:
        if resume:
            raise FileNotFoundError(f"No progress checkpoint found to resume: {progress_path}")
        progress = {"fingerprint": fingerprint, "config": config, "completed": {}}
        _json_dump(progress_path, progress)

    all_fold_results: dict[str, dict[str, Any]] = defaultdict(dict)
    for spec in candidates:
        for outer_index, (outer_train, outer_test) in enumerate(outer_folds):
            key = f"{spec.name}::{outer_index}"
            if key in progress["completed"]:
                result = progress["completed"][key]
                all_fold_results[spec.name][str(outer_index)] = result
                continue
            y_train, group_train = y[outer_train], groups[outer_train]
            inner_support = _group_class_support(y_train, group_train)
            inner_n = min(requested_inner_splits, inner_support)
            parameter_scores: list[dict[str, Any]] = []
            best_params: dict[str, Any] | None = None
            best_score = -1.0
            if inner_n >= 2 and len(spec.parameter_grid) > 1:
                inner_folds_local = stratified_group_folds(y_train, group_train, inner_n, seed + outer_index + 1)
                for params in spec.parameter_grid:
                    scores = []
                    errors = []
                    for inner_train_local, inner_val_local in inner_folds_local:
                        try:
                            estimator = spec.create(params, seed + outer_index)
                            estimator.fit(x[outer_train][inner_train_local], y_train[inner_train_local])
                            pred = estimator.predict(x[outer_train][inner_val_local]).astype(str)
                            scores.append(macro_f1(y_train[inner_val_local], pred, classes))
                        except Exception as exc:
                            errors.append(f"{type(exc).__name__}: {exc}")
                    score = float(np.mean(scores)) if scores else -1.0
                    parameter_scores.append({"params": params, "scores": scores, "mean_macro_f1": score, "errors": errors})
                    if score > best_score:
                        best_score, best_params = score, params
            if best_params is None:
                best_params = spec.parameter_grid[0]
                parameter_scores = [{"params": best_params, "scores": [], "mean_macro_f1": None, "errors": ["inner CV unavailable; used fixed first configuration"]}]
            try:
                estimator = spec.create(best_params, seed + outer_index)
                estimator.fit(x[outer_train], y_train)
                pred = estimator.predict(x[outer_test]).astype(str)
                probabilities = _align_probabilities(estimator, x[outer_test], classes)
                metric = classification_metrics(y[outer_test], pred, probabilities, classes)
                result = {
                    "parameters": best_params,
                    "inner_parameter_scores": parameter_scores,
                    "test_indices": outer_test.tolist(),
                    "y_pred": pred.tolist(),
                    "probabilities": probabilities.tolist(),
                    "metrics": metric,
                    "error": "",
                }
            except Exception as exc:
                result = {
                    "parameters": best_params,
                    "inner_parameter_scores": parameter_scores,
                    "test_indices": outer_test.tolist(),
                    "y_pred": [], "probabilities": [], "metrics": {},
                    "error": f"{type(exc).__name__}: {exc}",
                }
            progress["completed"][key] = result
            _json_dump(progress_path, progress)
            all_fold_results[spec.name][str(outer_index)] = result

    summary: dict[str, Any] = {}
    prediction_rows: dict[str, list[Any]] = {}
    full_folds = []
    for fold_index, (_, test) in enumerate(outer_folds):
        for idx in test:
            full_folds.append({"sample_id": sample_ids[idx] if sample_ids else str(idx), "row_index": int(idx), "outer_test_fold": fold_index + 1, "group_id": groups[idx], "target": y[idx]})
    comparison_rows = []
    for spec in candidates:
        fold_scores = []
        oof_pred: list[str | None] = [None] * len(y)
        oof_prob = np.full((len(y), len(classes)), np.nan, dtype=float)
        fold_params = []
        errors = []
        for fold_index in range(outer_splits):
            result = all_fold_results[spec.name].get(str(fold_index), {})
            fold_params.append(result.get("parameters", {}))
            if result.get("error"):
                errors.append({"fold": fold_index + 1, "error": result["error"]})
                continue
            fold_scores.append(result["metrics"].get("macro_f1", 0.0))
            test = result["test_indices"]
            for position, idx in enumerate(test):
                oof_pred[idx] = result["y_pred"][position]
                oof_prob[idx] = result["probabilities"][position]
        complete = bool(fold_scores) and all(p is not None for p in oof_pred)
        if complete:
            overall = classification_metrics(y, np.asarray(oof_pred), oof_prob, classes)
            summary[spec.name] = {
                "outer_fold_macro_f1_mean": float(np.mean(fold_scores)),
                "outer_fold_macro_f1_sd": float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0,
                "outer_fold_macro_f1_scores": fold_scores,
                "out_of_fold": overall,
                "parameters_by_fold": fold_params,
                "errors": errors,
            }
            prediction_rows[spec.name] = oof_pred
            for cls_index, cls in enumerate(classes):
                prediction_rows[f"{spec.name}__prob__{cls}"] = oof_prob[:, cls_index].tolist()
            comparison_rows.append({
                "model": spec.name,
                "backend": spec.backend,
                "outer_fold_macro_f1_mean": summary[spec.name]["outer_fold_macro_f1_mean"],
                "outer_fold_macro_f1_sd": summary[spec.name]["outer_fold_macro_f1_sd"],
                "oof_macro_f1": overall["macro_f1"],
                "oof_accuracy": overall["accuracy"],
                "oof_balanced_accuracy": overall["balanced_accuracy"],
                "oof_mcc": overall["mcc"],
                "errors": "",
            })
        else:
            summary[spec.name] = {"outer_fold_macro_f1_mean": None, "outer_fold_macro_f1_sd": None, "outer_fold_macro_f1_scores": fold_scores, "errors": errors or [{"error": "incomplete out-of-fold predictions"}]}
            comparison_rows.append({"model": spec.name, "backend": spec.backend, "outer_fold_macro_f1_mean": "", "outer_fold_macro_f1_sd": "", "oof_macro_f1": "", "oof_accuracy": "", "oof_balanced_accuracy": "", "oof_mcc": "", "errors": json.dumps(errors)})

    valid = [row for row in comparison_rows if isinstance(row["outer_fold_macro_f1_mean"], (int, float))]
    if not valid:
        raise RuntimeError("No candidate completed all outer folds; inspect progress.json for errors.")
    selected = sorted(valid, key=lambda row: (-row["outer_fold_macro_f1_mean"], row["outer_fold_macro_f1_sd"], row["model"]))[0]["model"]
    selected_spec = next(s for s in candidates if s.name == selected)
    selected_params = [r.get("parameters", {}) for r in all_fold_results[selected].values()]
    counts = Counter(_parameter_key(p) for p in selected_params)
    winning_param_key = sorted(counts, key=lambda key: (-counts[key], key))[0]
    final_params = json.loads(winning_param_key)
    final_model = selected_spec.create(final_params, seed).fit(x, y)
    model_path = run_dir / "selected_pipeline.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(final_model, handle, protocol=pickle.HIGHEST_PROTOCOL)

    sample_ids = sample_ids or [str(i) for i in range(len(y))]
    pred_rows = []
    for idx in range(len(y)):
        row = {"sample_id": sample_ids[idx], "row_index": idx, "target": y[idx], "group_id": groups[idx]}
        for spec in candidates:
            row[f"pred__{spec.name}"] = prediction_rows.get(spec.name, [""] * len(y))[idx]
            for cls in classes:
                probs = prediction_rows.get(f"{spec.name}__prob__{cls}", [""] * len(y))
                row[f"prob__{spec.name}__{cls}"] = probs[idx]
        pred_rows.append(row)
    fields = list(pred_rows[0].keys()) if pred_rows else []
    _csv_dump(run_dir / "oof_predictions.csv", pred_rows, fields)
    _csv_dump(run_dir / "split_assignments.csv", full_folds, ["sample_id", "row_index", "outer_test_fold", "group_id", "target"])
    _csv_dump(run_dir / "model_comparison.csv", comparison_rows, ["model", "backend", "outer_fold_macro_f1_mean", "outer_fold_macro_f1_sd", "oof_macro_f1", "oof_accuracy", "oof_balanced_accuracy", "oof_mcc", "errors"])

    selected_metrics = summary[selected]["out_of_fold"]
    _json_dump(run_dir / "model_comparison.json", {"task": task_name, "selection_metric": "mean outer-fold macro-F1", "selected_model": selected, "models": summary})
    _json_dump(run_dir / "metrics.json", {
        "task": task_name,
        "target_definition": target_definition,
        "classes": classes,
        "sample_count": len(y),
        "class_counts": dict(Counter(y.tolist())),
        "outer_fold_count": outer_splits,
        "inner_fold_policy": f"up to {requested_inner_splits}, bounded by per-class group support inside each outer training fold",
        "grouping": "perceptual/exact duplicate cluster; biological animal/cornea identifiers absent",
        "selected_model": selected,
        "selected_model_final_fit_parameters": final_params,
        "selected_model_out_of_fold_metrics": selected_metrics,
        "models": summary,
        "limitations": [
            "This exploratory task predicts folder group only and is not severity grading.",
            "Images from the same animal/cornea/field could not be grouped because those IDs were not supplied.",
            "Feature processing uses RGB signals and luminance; no pretrained visual embedding was available locally.",
            "OOF CV estimates are exploratory; no independent test set or biological grouping metadata was supplied.",
        ],
        "run_metadata": run_metadata or {},
    })
    _json_dump(run_dir / "model_manifest.json", {
        "task": task_name,
        "target_definition": target_definition,
        "class_map": {cls: idx for idx, cls in enumerate(classes)},
        "selected_model": selected,
        "model_file": model_path.name,
        "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "preprocessing": FEATURE_CONFIG,
        "feature_schema_file": "feature_schema.json",
        "feature_count": int(x.shape[1]),
        "random_seed": seed,
        "training_rows": len(y),
        "training_data_fingerprint": fingerprint,
        "training_data_manifest": "training_manifest.csv",
        "split_assignments": "split_assignments.csv",
        "out_of_fold_predictions": "oof_predictions.csv",
        "checkpoint_provenance": "No pretrained checkpoint used; handcrafted image features only.",
        "limitations": "Exploratory source-folder classification; no biological group IDs; not severity grading and not evidence of clinical readiness.",
    })

    cm = np.asarray(selected_metrics["confusion_matrix"], dtype=int)
    cm_rows = [{"true_class": cls, **{f"pred_{pred}": int(cm[i, j]) for j, pred in enumerate(classes)}} for i, cls in enumerate(classes)]
    _csv_dump(run_dir / "confusion_matrix.csv", cm_rows, ["true_class"] + [f"pred_{cls}" for cls in classes])
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set(xticks=np.arange(len(classes)), yticks=np.arange(len(classes)), xticklabels=classes, yticklabels=classes, xlabel="Predicted", ylabel="True", title=f"OOF confusion matrix — {selected}")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(run_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4))
        sorted_rows = sorted(valid, key=lambda row: row["outer_fold_macro_f1_mean"], reverse=True)
        ax.bar([r["model"] for r in sorted_rows], [r["outer_fold_macro_f1_mean"] for r in sorted_rows], yerr=[r["outer_fold_macro_f1_sd"] for r in sorted_rows], capsize=3)
        ax.set_ylabel("Outer fold macro-F1")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", labelrotation=30)
        fig.tight_layout()
        fig.savefig(run_dir / "model_comparison.png", dpi=150)
        plt.close(fig)
    except Exception as exc:
        (run_dir / "plot_generation_error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")

    metadata = {
        "run_id": run_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "random_seed": seed,
        "dataset_fingerprint": fingerprint,
        "selected_model": selected,
        "candidate_backends": [{"name": s.name, "backend": s.backend, "grid_size": len(s.parameter_grid)} for s in candidates],
        "run_metadata": run_metadata or {},
    }
    _json_dump(run_dir / "training_config.json", {"cv": config, "feature_config": FEATURE_CONFIG, **metadata})
    _json_dump(run_dir / "feature_schema.json", {"features": list(run_metadata.get("feature_names", [])) if run_metadata else [], "preprocessing": FEATURE_CONFIG})
    return {"selected_model": selected, "metrics": selected_metrics, "comparison": comparison_rows, "run_dir": str(run_dir), "model_path": str(model_path)}
