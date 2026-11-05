"""Ordinal classification for Control < Mild < Moderate < Severe (Frank & Hall cumulative decomposition).

Used only for the severity task. Experimental conditions are nominal, so the ordinal model and the
ordinal metrics (QWK, MAE) are not applied to the condition pilot.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression


class CumulativeOrdinalClassifier(ClassifierMixin, BaseEstimator):
    """K-1 binary models P(y > k); class probabilities from successive differences (clipped, renormalised)."""

    def __init__(self, classes_order=("Control", "Mild", "Moderate", "Severe"), base_estimator=None):
        self.classes_order = classes_order
        self.base_estimator = base_estimator

    def fit(self, x, y):
        order = list(self.classes_order)
        y = np.asarray(y)
        present = [c for c in order if c in set(y)]
        if len(present) < 2:
            raise ValueError("Ordinal model needs at least two classes present")
        self.classes_ = np.array(present)
        rank = np.array([present.index(v) for v in y])
        base = self.base_estimator or LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")
        self.models_ = []
        for k in range(len(present) - 1):
            target = (rank > k).astype(int)
            self.models_.append(clone(base).fit(x, target))
        return self

    def predict_proba(self, x):
        gt = np.column_stack([m.predict_proba(x)[:, 1] for m in self.models_])  # P(y > k)
        gt = np.minimum.accumulate(gt, axis=1)  # enforce monotonicity
        k = len(self.classes_)
        probs = np.empty((len(gt), k))
        probs[:, 0] = 1 - gt[:, 0]
        for j in range(1, k - 1):
            probs[:, j] = gt[:, j - 1] - gt[:, j]
        probs[:, k - 1] = gt[:, -1]
        probs = np.clip(probs, 1e-9, None)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, x):
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


def quadratic_weighted_kappa(y_true, y_pred, order) -> float:
    order = list(order)
    k = len(order)
    t = np.array([order.index(v) for v in y_true])
    p = np.array([order.index(v) for v in y_pred])
    o = np.zeros((k, k))
    for a, b in zip(t, p):
        o[a, b] += 1
    w = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    e = np.outer(o.sum(1), o.sum(0)) / max(o.sum(), 1)
    denom = float((w * e).sum())
    return float(1 - (w * o).sum() / denom) if denom else 0.0


def mean_absolute_ordinal_error(y_true, y_pred, order) -> float:
    order = list(order)
    return float(np.mean([abs(order.index(a) - order.index(b)) for a, b in zip(y_true, y_pred)]))
