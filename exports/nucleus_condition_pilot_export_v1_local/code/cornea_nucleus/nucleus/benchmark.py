"""Leakage-safe benchmark for Nucleus classification (condition pilot or, once labelled, severity).

Design
  * Samples are unique original images; groups are leakage groups (exact + near-duplicate families).
  * Outer: StratifiedGroupKFold(5) repeated over seeds. Inner: StratifiedGroupKFold(3) on the outer-train
    originals for hyper-parameter selection (only for candidates with a grid).
  * Training rows = outer-train originals + their augmented views. Validation rows = untouched originals.
  * Standardisation / imputation are fitted inside each training fold (sklearn Pipeline).
  * Selection: highest mean outer-fold macro-F1; candidates within TIE_MARGIN are resolved by the
    pre-declared complexity order (simpler wins).
"""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from ..evaluate import classification_metrics
from .ordinal import CumulativeOrdinalClassifier, mean_absolute_ordinal_error, quadratic_weighted_kappa

TIE_MARGIN = 0.01
COMPLEXITY = {"majority": 0, "magnification_only": 0, "logreg": 1, "ordinal_logreg": 1, "linear_svm": 2, "rbf_svm": 3,
              "random_forest": 4, "extra_trees": 4, "hist_gb": 5, "xgboost": 5}
FEATURE_COMPLEXITY = {"magnification": 0, "handcrafted": 1, "resnet18": 2, "mobilenet_v3_large": 2, "efficientnet_b0": 2,
                      "dinov2_small": 2, "dinov2_small+handcrafted": 3}


class _XGB(ClassifierMixin, BaseEstimator):
    """Thin XGBoost wrapper with string labels."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, x, y):
        from xgboost import XGBClassifier
        self.le_ = LabelEncoder().fit(y)
        self.classes_ = self.le_.classes_
        self.m_ = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                                objective="multi:softprob", eval_metric="mlogloss", tree_method="hist", n_jobs=1,
                                random_state=self.seed).fit(x, self.le_.transform(y))
        return self

    def predict_proba(self, x):
        return self.m_.predict_proba(x)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class _Majority(ClassifierMixin, BaseEstimator):
    def fit(self, x, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.p_ = counts / counts.sum()
        return self

    def predict_proba(self, x):
        return np.tile(self.p_, (len(x), 1))

    def predict(self, x):
        return np.repeat(self.classes_[np.argmax(self.p_)], len(x))


def make_estimator(name: str, params: dict[str, Any], seed: int, classes_order: tuple[str, ...] | None = None):
    if name == "majority":
        return _Majority()
    if name == "magnification_only":
        return Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore")), ("clf", LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))])
    if name == "logreg":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed, **params)
    elif name == "ordinal_logreg":
        clf = CumulativeOrdinalClassifier(classes_order=classes_order, base_estimator=LogisticRegression(max_iter=5000, class_weight="balanced", **params))
    elif name == "linear_svm":
        clf = SVC(kernel="linear", probability=True, class_weight="balanced", random_state=seed, **params)
    elif name == "rbf_svm":
        clf = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed, gamma="scale", **params)
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=seed, **params)
    elif name == "extra_trees":
        clf = ExtraTreesClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=seed, **params)
    elif name == "hist_gb":
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, l2_regularization=1.0, class_weight="balanced", random_state=seed, **params)
    elif name == "xgboost":
        clf = _XGB(seed)
    else:
        raise ValueError(name)
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()), ("clf", clf)])


GRIDS: dict[str, list[dict[str, Any]]] = {
    "majority": [{}], "magnification_only": [{}],
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "ordinal_logreg": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "linear_svm": [{"C": c} for c in (0.001, 0.01, 0.1)],
    "rbf_svm": [{"C": c} for c in (1.0, 10.0)],
    "random_forest": [{"min_samples_leaf": 1, "max_features": "sqrt"}],
    "extra_trees": [{"min_samples_leaf": 1, "max_features": "sqrt"}],
    "hist_gb": [{}], "xgboost": [{}],
}


@dataclass
class Dataset:
    ids: list[str]
    y: np.ndarray
    groups: np.ndarray
    magnification: np.ndarray
    features: dict[str, np.ndarray]                 # feature_set -> (n_images, d) for originals
    view_features: dict[str, dict[str, np.ndarray]]  # policy -> feature_set -> (n_images, n_views, d)
    classes: list[str]


def _rows(ds: Dataset, fs: str, idx: np.ndarray, policy: str) -> tuple[np.ndarray, np.ndarray]:
    if fs == "magnification":
        return ds.magnification[idx].reshape(-1, 1), ds.y[idx]
    x = ds.features[fs][idx]
    y = ds.y[idx]
    if policy != "none":
        v = ds.view_features[policy][fs][idx]          # (n, k, d)
        x = np.concatenate([x, v.reshape(-1, v.shape[-1])])
        y = np.concatenate([y, np.repeat(y, v.shape[1])])
    return x, y


def _macro_f1(y_true, y_pred, classes):
    f = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c)); fp = np.sum((y_true != c) & (y_pred == c)); fn = np.sum((y_true == c) & (y_pred != c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def _align(proba: np.ndarray, est_classes, classes: list[str]) -> np.ndarray:
    out = np.zeros((len(proba), len(classes)))
    for j, c in enumerate(est_classes):
        out[:, classes.index(c)] = proba[:, j]
    s = out.sum(axis=1, keepdims=True)
    return out / np.where(s > 0, s, 1)


def _fit_predict(ds, fs, model, params, tr, va, policy, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y = _rows(ds, fs, tr, policy)
        est = make_estimator(model, params, seed, tuple(ds.classes)).fit(x, y)
        xv = ds.magnification[va].reshape(-1, 1) if fs == "magnification" else ds.features[fs][va]
        proba = _align(est.predict_proba(xv), list(est.classes_), ds.classes)
    return proba


def _select_params(ds, fs, model, tr, policy, seed):
    grid = GRIDS[model]
    if len(grid) == 1:
        return grid[0], []
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 1000)
    scores = []
    for params in grid:
        fold_scores = []
        for itr, iva in inner.split(np.zeros(len(tr)), ds.y[tr], ds.groups[tr]):
            p = _fit_predict(ds, fs, model, params, tr[itr], tr[iva], policy, seed)
            fold_scores.append(_macro_f1(ds.y[tr[iva]], np.array(ds.classes)[p.argmax(1)], ds.classes))
        scores.append(float(np.mean(fold_scores)))
    best = int(np.argmax(scores))
    return grid[best], [{"params": g, "inner_macro_f1": s} for g, s in zip(grid, scores)]


def outer_splits(ds: Dataset, seeds: list[int], n_splits: int = 5) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    out = []
    for seed in seeds:
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for k, (tr, va) in enumerate(cv.split(np.zeros(len(ds.y)), ds.y, ds.groups)):
            assert not set(ds.groups[tr]) & set(ds.groups[va]), "group leakage"
            out.append((seed, k, tr, va))
    return out


def _one_fold(ds, fs, model, policy, seed, k, tr, va):
    params, inner = _select_params(ds, fs, model, tr, policy, seed)
    proba = _fit_predict(ds, fs, model, params, tr, va, policy, seed)
    return {"seed": seed, "fold": k, "val_idx": va.tolist(), "proba": proba.tolist(), "params": params, "inner": inner}


def evaluate_candidate(ds: Dataset, fs: str, model: str, policy: str, splits, n_jobs: int = 6) -> dict[str, Any]:
    folds = Parallel(n_jobs=n_jobs)(delayed(_one_fold)(ds, fs, model, policy, s, k, tr, va) for s, k, tr, va in splits)
    classes = ds.classes
    fold_f1, fold_bacc, per_repeat = [], [], {}
    oof_rows = []
    for f in folds:
        va = np.array(f["val_idx"]); p = np.array(f["proba"]); pred = np.array(classes)[p.argmax(1)]
        fold_f1.append(_macro_f1(ds.y[va], pred, classes))
        fold_bacc.append(float(np.mean([np.mean(pred[ds.y[va] == c] == c) for c in classes if np.any(ds.y[va] == c)])))
        rep = per_repeat.setdefault(f["seed"], {"idx": [], "proba": []})
        rep["idx"].extend(va.tolist()); rep["proba"].extend(p.tolist())
        for i, row in zip(va, p):
            oof_rows.append({"repeat_seed": f["seed"], "outer_fold": f["fold"], "image_id": ds.ids[i], "true": ds.y[i],
                             "pred": classes[int(np.argmax(row))], **{f"p_{c}": float(v) for c, v in zip(classes, row)}})
    pooled = []
    for seed, rep in per_repeat.items():
        idx = np.array(rep["idx"]); proba = np.array(rep["proba"])
        order = np.argsort(idx); idx, proba = idx[order], proba[order]
        pooled.append(metrics(ds.y[idx], proba, classes))
    return {
        "feature_set": fs, "model": model, "policy": policy,
        "outer_macro_f1_mean": float(np.mean(fold_f1)), "outer_macro_f1_sd": float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0,
        "outer_balanced_accuracy_mean": float(np.mean(fold_bacc)),
        "pooled_oof_macro_f1_mean_over_repeats": float(np.mean([m["macro_f1"] for m in pooled])),
        "pooled_oof_balanced_accuracy_mean_over_repeats": float(np.mean([m["balanced_accuracy"] for m in pooled])),
        "pooled_oof_mcc_mean_over_repeats": float(np.mean([m["mcc"] for m in pooled])),
        "pooled_metrics_first_repeat": pooled[0], "fold_macro_f1": fold_f1,
        "selected_params_per_fold": [f["params"] for f in folds], "oof": oof_rows,
    }


def metrics(y_true: np.ndarray, proba: np.ndarray, classes: list[str], ordinal_order: tuple[str, ...] | None = None) -> dict[str, Any]:
    pred = np.array(classes)[proba.argmax(1)]
    m = classification_metrics(np.asarray(y_true), pred, proba, list(classes))
    pr = {}
    for j, c in enumerate(classes):
        truth = (np.asarray(y_true) == c).astype(int)
        if 0 < truth.sum() < len(truth):
            pr[c] = float(average_precision_score(truth, proba[:, j]))
    m["per_class_pr_auc"] = pr
    m["macro_pr_auc"] = float(np.mean(list(pr.values()))) if len(pr) == len(classes) else None
    if ordinal_order:
        m["quadratic_weighted_kappa"] = quadratic_weighted_kappa(y_true, pred, ordinal_order)
        m["mean_absolute_ordinal_error"] = mean_absolute_ordinal_error(y_true, pred, ordinal_order)
    else:
        m["quadratic_weighted_kappa"] = None
        m["mean_absolute_ordinal_error"] = None
        m["ordinal_metrics_note"] = "Not applicable: experimental conditions are nominal, not ordered severity grades."
    return m


def select_best(results: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [r for r in results if r["model"] not in {"majority", "magnification_only"}]
    top = max(r["outer_macro_f1_mean"] for r in eligible)
    tied = [r for r in eligible if r["outer_macro_f1_mean"] >= top - TIE_MARGIN]
    tied.sort(key=lambda r: (COMPLEXITY[r["model"]] + FEATURE_COMPLEXITY.get(r["feature_set"], 3), -r["outer_macro_f1_mean"]))
    best = tied[0]
    best["selection_rule"] = (f"highest mean outer-fold macro-F1 ({top:.3f}); {len(tied)} candidate(s) within {TIE_MARGIN} "
                              "resolved by pre-declared complexity order (simpler model/feature set preferred)")
    best["tied_candidates"] = [f"{r['feature_set']}/{r['model']} ({r['outer_macro_f1_mean']:.3f})" for r in tied]
    return best


def final_params(ds: Dataset, fs: str, model: str, policy: str, seed: int = 42) -> tuple[dict[str, Any], list]:
    return _select_params(ds, fs, model, np.arange(len(ds.y)), policy, seed)


def fit_final(ds: Dataset, fs: str, model: str, params: dict[str, Any], policy: str, seed: int = 42):
    x, y = _rows(ds, fs, np.arange(len(ds.y)), policy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return make_estimator(model, params, seed, tuple(ds.classes)).fit(x, y)
