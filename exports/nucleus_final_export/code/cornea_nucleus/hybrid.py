"""Fold-local hybrid fusion and leakage-safe stacking primitives.

Callers must compute fixed embeddings with a frozen, provenance-recorded visual
backbone. Embedding extraction is deterministic; all learned scaling, PCA,
weight selection, and meta-classification here is fitted only on supplied train
rows or training-only out-of-fold predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .evaluate import macro_f1, stratified_group_folds
from .models import CandidateSpec, FoldStandardizer, NumpyPipeline


class HybridAClassifier:
    """Hybrid A: concatenate raw handcrafted and embedding vectors, then train-fold PCA and classifier."""

    def __init__(self, hand_feature_count: int, n_components: int = 32, classifier: str = "numpy_logistic", params: dict[str, Any] | None = None, seed: int = 42):
        self.hand_feature_count = int(hand_feature_count)
        self.n_components = int(n_components)
        self.classifier_name = classifier
        self.params = dict(params or {"inverse_regularization": 1.0})
        self.seed = seed

    def fit(self, hand: np.ndarray, embeddings: np.ndarray, y: np.ndarray) -> "HybridAClassifier":
        combined = np.concatenate([np.asarray(hand, float), np.asarray(embeddings, float)], axis=1)
        self.scaler_ = FoldStandardizer().fit(combined)
        scaled = self.scaler_.transform(combined)
        self.pca_mean_ = scaled.mean(axis=0)
        centered = scaled - self.pca_mean_
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        components = min(self.n_components, max(1, len(y) - 1), vt.shape[0])
        self.components_ = vt[:components]
        reduced = centered @ self.components_.T
        if self.classifier_name not in {"numpy_logistic", "numpy_rbf_kernel_ridge"}:
            raise ValueError(f"Unsupported NumPy hybrid classifier {self.classifier_name}")
        self.classifier_ = NumpyPipeline(self.classifier_name, self.params).fit(reduced, y)
        self.classes_ = self.classifier_.classes_
        return self

    def _transform(self, hand: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
        combined = np.concatenate([np.asarray(hand, float), np.asarray(embeddings, float)], axis=1)
        scaled = self.scaler_.transform(combined)
        return (scaled - self.pca_mean_) @ self.components_.T

    def predict_proba(self, hand: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
        return self.classifier_.predict_proba(self._transform(hand, embeddings))

    def predict(self, hand: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(hand, embeddings), axis=1)]


def select_probability_fusion_weight(
    hand_oof_probabilities: np.ndarray,
    embedding_oof_probabilities: np.ndarray,
    y_train: np.ndarray,
    classes: list[str],
    weights: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> tuple[float, dict[float, float]]:
    """Hybrid B: choose a scalar probability blend using training-only OOF rows.

    These must be generated entirely within the current training fold. Never
    pass outer test probabilities here. No calibrator is implied by this helper.
    """
    p_hand = np.asarray(hand_oof_probabilities, float)
    p_embed = np.asarray(embedding_oof_probabilities, float)
    y_train = np.asarray(y_train).astype(str)
    scores = {}
    for weight in weights:
        fused = weight * p_hand + (1.0 - weight) * p_embed
        prediction = np.asarray(classes)[np.argmax(fused, axis=1)]
        scores[float(weight)] = macro_f1(y_train, prediction, classes)
    best = sorted(scores, key=lambda weight: (-scores[weight], abs(weight - 0.5), weight))[0]
    return best, scores


@dataclass
class OOFStacker:
    """Hybrid C: train-fold OOF probabilities become meta-model features."""

    base_candidates: tuple[CandidateSpec, ...]
    meta_inverse_regularization: float = 1.0
    seed: int = 42
    folds: int = 3

    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "OOFStacker":
        x, y, groups = np.asarray(x, float), np.asarray(y).astype(str), np.asarray(groups).astype(str)
        self.classes_ = sorted(np.unique(y).tolist())
        n_splits = min(self.folds, min(len({groups[i] for i in range(len(y)) if y[i] == cls}) for cls in self.classes_))
        if n_splits < 2:
            raise ValueError("OOF stacking requires at least two independent groups per class.")
        splits = stratified_group_folds(y, groups, n_splits, self.seed)
        oof_parts = []
        self.base_models_ = []
        for candidate_index, spec in enumerate(self.base_candidates):
            params = spec.parameter_grid[0]
            oof = np.full((len(y), len(self.classes_)), np.nan, dtype=float)
            for train_idx, valid_idx in splits:
                estimator = spec.create(params, self.seed + candidate_index)
                estimator.fit(x[train_idx], y[train_idx])
                raw = estimator.predict_proba(x[valid_idx])
                for j, cls in enumerate(estimator.classes_):
                    oof[valid_idx, self.classes_.index(str(cls))] = raw[:, j]
            if not np.isfinite(oof).all():
                raise RuntimeError(f"Incomplete OOF predictions for {spec.name}")
            oof_parts.append(oof)
            model = spec.create(params, self.seed + candidate_index).fit(x, y)
            self.base_models_.append(model)
        self.meta_features_ = np.concatenate(oof_parts, axis=1)
        self.meta_model_ = NumpyPipeline("numpy_logistic", {"inverse_regularization": self.meta_inverse_regularization}).fit(self.meta_features_, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        parts = []
        for model in self.base_models_:
            raw = model.predict_proba(x)
            aligned = np.zeros((len(x), len(self.classes_)), dtype=float)
            for j, cls in enumerate(model.classes_):
                aligned[:, self.classes_.index(str(cls))] = raw[:, j]
            parts.append(aligned)
        return self.meta_model_.predict_proba(np.concatenate(parts, axis=1))

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.classes_)[np.argmax(self.predict_proba(x), axis=1)]
