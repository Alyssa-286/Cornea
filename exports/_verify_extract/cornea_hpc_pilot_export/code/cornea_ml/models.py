"""Compact classifiers and optional scikit-learn benchmark backends."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


class FoldStandardizer:
    """Median imputation and standardization fitted only on the current train fold."""

    def fit(self, x: np.ndarray) -> "FoldStandardizer":
        x = np.asarray(x, dtype=np.float64)
        medians = np.zeros(x.shape[1], dtype=np.float64)
        for column in range(x.shape[1]):
            valid = x[np.isfinite(x[:, column]), column]
            if len(valid):
                medians[column] = float(np.median(valid))
        self.medians_ = medians
        imputed = np.where(np.isfinite(x), x, self.medians_)
        self.mean_ = imputed.mean(axis=0)
        self.scale_ = imputed.std(axis=0)
        self.scale_ = np.where(self.scale_ < 1e-12, 1.0, self.scale_)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        imputed = np.where(np.isfinite(x), x, self.medians_)
        return (imputed - self.mean_) / self.scale_


class NumpySoftmaxClassifier:
    """Multinomial logistic regression implemented with NumPy and Adam."""

    def __init__(self, inverse_regularization: float = 1.0, max_iter: int = 1200, learning_rate: float = 0.04):
        self.inverse_regularization = float(inverse_regularization)
        self.max_iter = int(max_iter)
        self.learning_rate = float(learning_rate)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpySoftmaxClassifier":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        target_idx = np.searchsorted(self.classes_, y)
        n, d = x.shape
        k = len(self.classes_)
        targets = np.eye(k, dtype=np.float64)[target_idx]
        x1 = np.column_stack([x, np.ones(n)])
        weights = np.zeros((d + 1, k), dtype=np.float64)
        first = np.zeros_like(weights)
        second = np.zeros_like(weights)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        regularization = 1.0 / max(self.inverse_regularization, 1e-12)
        for step in range(1, self.max_iter + 1):
            logits = x1 @ weights
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            grad = (x1.T @ (probs - targets)) / max(n, 1)
            grad[:-1] += regularization * weights[:-1]
            first = beta1 * first + (1 - beta1) * grad
            second = beta2 * second + (1 - beta2) * (grad * grad)
            m_hat = first / (1 - beta1**step)
            v_hat = second / (1 - beta2**step)
            weights -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        self.weights_ = weights
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        x1 = np.column_stack([np.asarray(x, dtype=np.float64), np.ones(len(x))])
        return x1 @ self.weights_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self.decision_function(x)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class NumpyRBFKernelRidge:
    """Small-sample RBF kernel ridge classifier with one-hot targets."""

    def __init__(self, gamma: float = 0.01, alpha: float = 1.0):
        self.gamma = float(gamma)
        self.alpha = float(alpha)

    def _kernel(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a2 = np.sum(a * a, axis=1)[:, None]
        b2 = np.sum(b * b, axis=1)[None, :]
        d2 = np.maximum(a2 + b2 - 2 * a @ b.T, 0.0)
        return np.exp(-self.gamma * d2)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyRBFKernelRidge":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        target_idx = np.searchsorted(self.classes_, y)
        targets = np.eye(len(self.classes_), dtype=np.float64)[target_idx]
        self.x_train_ = x
        kernel = self._kernel(x, x)
        self.dual_ = np.linalg.solve(kernel + self.alpha * np.eye(len(x)), targets)
        return self

    def decision_function(self, x: np.ndarray) -> np.ndarray:
        return self._kernel(np.asarray(x, dtype=np.float64), self.x_train_) @ self.dual_

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits = self.decision_function(x)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class NumpyMajorityClassifier:
    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyMajorityClassifier":
        self.classes_, counts = np.unique(y, return_counts=True)
        self.probabilities_ = counts.astype(float) / counts.sum()
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.tile(self.probabilities_, (len(x), 1))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.repeat(self.classes_[np.argmax(self.probabilities_)], len(x))


class NumpyPipeline:
    """Serializable full preprocessing plus estimator pipeline."""

    def __init__(self, estimator_name: str, params: dict[str, Any]):
        self.estimator_name = estimator_name
        self.params = dict(params)

    def fit(self, x: np.ndarray, y: np.ndarray) -> "NumpyPipeline":
        self.scaler_ = FoldStandardizer().fit(x)
        z = self.scaler_.transform(x)
        if self.estimator_name == "numpy_logistic":
            self.estimator_ = NumpySoftmaxClassifier(**self.params).fit(z, y)
        elif self.estimator_name == "numpy_rbf_kernel_ridge":
            self.estimator_ = NumpyRBFKernelRidge(**self.params).fit(z, y)
        elif self.estimator_name == "majority_baseline":
            self.estimator_ = NumpyMajorityClassifier().fit(z, y)
        else:
            raise ValueError(f"Unknown NumPy model: {self.estimator_name}")
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.estimator_.predict_proba(self.scaler_.transform(x))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class SklearnPipeline:
    """Lazy optional wrapper; learned imputation/scaling stay inside each fold."""

    def __init__(self, estimator_name: str, params: dict[str, Any], random_state: int = 42):
        self.estimator_name, self.params, self.random_state = estimator_name, dict(params), random_state

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SklearnPipeline":
        from sklearn.impute import SimpleImputer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        y_fit = np.asarray(y)
        if self.estimator_name == "logistic_regression":
            from sklearn.linear_model import LogisticRegression
            model = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=self.random_state, **self.params)
        elif self.estimator_name == "linear_svm":
            from sklearn.svm import SVC
            model = SVC(kernel="linear", probability=True, class_weight="balanced", random_state=self.random_state, **self.params)
        elif self.estimator_name == "rbf_svm":
            from sklearn.svm import SVC
            model = SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=self.random_state, **self.params)
        elif self.estimator_name == "random_forest":
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=self.random_state, **self.params)
        elif self.estimator_name == "extra_trees":
            from sklearn.ensemble import ExtraTreesClassifier
            model = ExtraTreesClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=self.random_state, **self.params)
        elif self.estimator_name == "hist_gradient_boosting":
            from sklearn.ensemble import HistGradientBoostingClassifier
            model = HistGradientBoostingClassifier(random_state=self.random_state, **self.params)
        elif self.estimator_name == "xgboost":
            from xgboost import XGBClassifier
            self.classes_ = np.unique(y_fit)
            y_fit = np.searchsorted(self.classes_, y_fit)
            model = XGBClassifier(
                n_estimators=250, max_depth=3, learning_rate=0.05,
                objective="multi:softprob", num_class=len(self.classes_),
                eval_metric="mlogloss", tree_method="hist", n_jobs=1,
                random_state=self.random_state, **self.params,
            )
        else:
            raise ValueError(f"Unknown scikit-learn model: {self.estimator_name}")
        self.pipeline_ = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("classifier", model),
        ])
        self.pipeline_.fit(x, y_fit)
        if self.estimator_name != "xgboost":
            self.classes_ = self.pipeline_.named_steps["classifier"].classes_
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.pipeline_.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.estimator_name == "xgboost":
            return self.classes_[np.argmax(self.predict_proba(x), axis=1)]
        return self.pipeline_.predict(x)


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    parameter_grid: tuple[dict[str, Any], ...]
    backend: str

    def create(self, params: dict[str, Any], seed: int = 42) -> Any:
        if self.backend == "numpy":
            return NumpyPipeline(self.name, params)
        return SklearnPipeline(self.name, params, random_state=seed)


def available_candidates(seed: int = 42) -> tuple[list[CandidateSpec], dict[str, str]]:
    """Return runnable benchmark candidates and explicit unavailable backends."""
    candidates = [
        CandidateSpec("majority_baseline", ({},), "numpy"),
        CandidateSpec("numpy_logistic", tuple({"inverse_regularization": c} for c in (0.01, 0.1, 1.0, 10.0)), "numpy"),
        CandidateSpec("numpy_rbf_kernel_ridge", tuple({"gamma": g, "alpha": a} for g in (0.001, 0.01, 0.05) for a in (0.1, 1.0)), "numpy"),
    ]
    unavailable: dict[str, str] = {}
    if importlib.util.find_spec("xgboost") is None:
        unavailable["xgboost"] = "XGBoost is not installed; HistGradientBoostingClassifier is used as the maintained fallback when scikit-learn is available."
    if importlib.util.find_spec("sklearn") is None:
        reason = "scikit-learn is not installed and package download was unavailable in this environment"
        for name in ("logistic_regression", "linear_svm", "rbf_svm", "random_forest", "extra_trees", "hist_gradient_boosting"):
            unavailable[name] = reason
    else:
        candidates.extend([
            CandidateSpec("logistic_regression", tuple({"C": c} for c in (0.01, 0.1, 1.0, 10.0)), "sklearn"),
            CandidateSpec("linear_svm", tuple({"C": c} for c in (0.1, 1.0, 10.0)), "sklearn"),
            CandidateSpec("rbf_svm", tuple({"C": c, "gamma": g} for c in (0.1, 1.0, 10.0) for g in ("scale", 0.01)), "sklearn"),
            CandidateSpec("random_forest", ({"max_depth": None, "min_samples_leaf": 1}, {"max_depth": 6, "min_samples_leaf": 2}), "sklearn"),
            CandidateSpec("extra_trees", ({"max_depth": None, "min_samples_leaf": 1}, {"max_depth": 6, "min_samples_leaf": 2}), "sklearn"),
        ])
        if importlib.util.find_spec("xgboost") is not None:
            candidates.append(CandidateSpec("xgboost", ({"subsample": 0.8, "colsample_bytree": 0.8}, {"subsample": 1.0, "colsample_bytree": 1.0}), "sklearn"))
        else:
            candidates.append(CandidateSpec("hist_gradient_boosting", ({"max_iter": 100, "l2_regularization": 1.0}, {"max_iter": 150, "l2_regularization": 4.0}), "sklearn"))
    return candidates, unavailable
