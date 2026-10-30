"""Frozen DINOv2 embeddings and block-aware hybrid estimators for the PAMR source-group pilot.

Every estimator here receives the same matrix layout:

    column 0              integer duplicate-group code (only used to build grouped
                          internal folds inside the training rows; never a feature)
    columns 1 .. 1+H      handcrafted descriptors (cornea_ml.features schema)
    columns 1+H ..        frozen DINOv2 embedding (POOLING below)

All imputation, scaling, PCA, fusion-weight selection and stacking are fitted on the
rows passed to ``fit`` only, so inside nested CV they never see outer-test labels.
The task is h7/hm7/m7 experimental source-group prediction, not severity grading.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "facebook/dinov2-small"
REVISION = "ed25f3a31f01632728cabb09d1542f84ab7b0056"
POOLING = "concat(CLS token, mean of patch tokens) of Dinov2Model.last_hidden_state (post-layernorm); 2 x 384 = 768 float32"
PROCESSOR_POLICY = "AutoImageProcessor (BitImageProcessor, use_fast=False): RGB, resize shortest edge 256 bicubic, center crop 224, ImageNet mean/std"
FRAME_POLICY = "first frame, converted to RGB (identical to handcrafted pipeline)"
CHECKPOINT_FILES = ("config.json", "preprocessor_config.json", "model.safetensors", "README.md")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(checkpoint: Path) -> dict[str, Any]:
    """Check files, hashes, config, processor and every safetensors tensor; raise on failure."""
    checkpoint = Path(checkpoint)
    report: dict[str, Any] = {"checkpoint": str(checkpoint.resolve()), "model_id": MODEL_ID, "revision": REVISION, "checks": {}}
    provenance = json.loads((checkpoint / "checkpoint_provenance.json").read_text(encoding="utf-8"))
    if provenance.get("revision") != REVISION or provenance.get("model_id") != MODEL_ID:
        raise RuntimeError(f"Provenance revision/model mismatch: {provenance.get('model_id')}@{provenance.get('revision')}")
    hashes = {}
    for name in CHECKPOINT_FILES:
        path = checkpoint / name
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file missing: {path}")
        hashes[name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        recorded = provenance["files"][name]
        if hashes[name] != recorded:
            raise RuntimeError(f"{name} differs from recorded provenance: {hashes[name]} vs {recorded}")
    report["files"] = hashes
    report["checks"]["hashes_match_provenance"] = True
    # Hugging Face download metadata: line 1 = commit, line 2 = etag (LFS etag is the SHA-256).
    meta_dir = checkpoint / ".cache" / "huggingface" / "download"
    meta = (meta_dir / "model.safetensors.metadata").read_text(encoding="utf-8").split()
    if meta[0] != REVISION or meta[1] != hashes["model.safetensors"]["sha256"]:
        raise RuntimeError(f"model.safetensors download metadata mismatch: {meta[:2]}")
    for name in ("config.json", "preprocessor_config.json", "README.md"):
        commit = (meta_dir / f"{name}.metadata").read_text(encoding="utf-8").split()[0]
        if commit != REVISION:
            raise RuntimeError(f"{name} was downloaded from commit {commit}, not {REVISION}")
    report["checks"]["download_metadata_commit_and_lfs_etag_match"] = True
    leftovers = sorted(p.name for p in checkpoint.rglob("*.incomplete"))
    if leftovers:
        raise RuntimeError(f"Incomplete download fragments present: {leftovers}")
    report["checks"]["no_incomplete_fragments"] = True

    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    expected = {"model_type": "dinov2", "hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 6, "patch_size": 14}
    bad = {k: config.get(k) for k, v in expected.items() if config.get(k) != v}
    if bad:
        raise RuntimeError(f"Unexpected DINOv2-small config values: {bad}")
    report["checks"]["config_matches_dinov2_small"] = True

    from safetensors import safe_open
    import torch
    tensor_count, parameter_count = 0, 0
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt") as handle:
        for key in handle.keys():
            tensor = handle.get_tensor(key)
            if not bool(torch.isfinite(tensor).all()):
                raise RuntimeError(f"Non-finite values in tensor {key}")
            tensor_count += 1
            parameter_count += tensor.numel()
    report["safetensors"] = {"tensor_count": tensor_count, "parameter_count": int(parameter_count), "all_finite": True}

    from transformers import AutoImageProcessor, AutoModel
    processor = AutoImageProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
    model, info = AutoModel.from_pretrained(checkpoint, local_files_only=True, use_safetensors=True, output_loading_info=True)
    missing = list(info.get("missing_keys", []))
    unexpected = list(info.get("unexpected_keys", []))
    mismatched = [str(m) for m in info.get("mismatched_keys", [])]
    if missing or mismatched:
        raise RuntimeError(f"Checkpoint load incomplete: missing={missing} mismatched={mismatched}")
    report["load"] = {"processor_class": type(processor).__name__, "model_class": type(model).__name__,
                      "missing_keys": missing, "unexpected_keys": unexpected, "mismatched_keys": mismatched,
                      "crop_size": getattr(processor, "crop_size", None), "image_mean": list(processor.image_mean), "image_std": list(processor.image_std)}
    report["checks"]["processor_and_model_load_local_only"] = True
    report["status"] = "passed"
    return report


class DinoV2Embedder:
    """Frozen, CPU-only DINOv2-small feature extractor loaded from local files only."""

    def __init__(self, checkpoint: str | Path, threads: int | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        if threads:
            torch.set_num_threads(int(threads))
        self.torch = torch
        self.checkpoint = Path(checkpoint)
        self.processor = AutoImageProcessor.from_pretrained(self.checkpoint, local_files_only=True, use_fast=False)
        self.model = AutoModel.from_pretrained(self.checkpoint, local_files_only=True, use_safetensors=True).eval().to("cpu")
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def embed(self, images: list) -> np.ndarray:
        inputs = self.processor(images=[image.convert("RGB") for image in images], return_tensors="pt")
        with self.torch.inference_mode():
            hidden = self.model(pixel_values=inputs["pixel_values"]).last_hidden_state
        cls = hidden[:, 0]
        patches = hidden[:, 1:].mean(dim=1)
        return self.torch.cat([cls, patches], dim=1).cpu().numpy().astype(np.float32)


def embedding_cache_key(checkpoint_hashes: dict[str, Any], images: list[tuple[str, str]], torch_version: str, transformers_version: str) -> tuple[str, dict[str, Any]]:
    """Cache key = SHA-256 of model identity, preprocessing, pooling, ordered image hashes and runtime versions."""
    payload = {
        "model_id": MODEL_ID, "revision": REVISION,
        "checkpoint_files_sha256": {k: v["sha256"] for k, v in sorted(checkpoint_hashes.items())},
        "processor": PROCESSOR_POLICY, "pooling": POOLING, "frame_policy": FRAME_POLICY, "dtype": "float32", "device": "cpu",
        "images_ordered_image_id_sha256": [list(item) for item in images],
        "torch": torch_version, "transformers": transformers_version,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest(), payload


# ---------------------------------------------------------------- estimators

def _split(x: np.ndarray, n_hand: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    return x[:, 0].astype(np.int64), x[:, 1:1 + n_hand], x[:, 1 + n_hand:]


def _block_pipeline(n_rows: int, n_cols: int, *, classifier: str = "logistic", C: float = 1.0, gamma: Any = "scale", pca: int | None = None, seed: int = 42):
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    if pca:
        steps.append(("pca", PCA(n_components=int(min(pca, n_rows - 1, n_cols)), whiten=True, svd_solver="full", random_state=seed)))
    if classifier == "logistic":
        model = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=seed)
    elif classifier == "linear_svm":
        model = SVC(kernel="linear", C=C, probability=True, class_weight="balanced", random_state=seed)
    elif classifier == "rbf_svm":
        model = SVC(kernel="rbf", C=C, gamma=gamma, probability=True, class_weight="balanced", random_state=seed)
    else:
        raise ValueError(classifier)
    steps.append(("classifier", model))
    return Pipeline(steps)


def _aligned(model: Any, x: np.ndarray, classes: list[str]) -> np.ndarray:
    raw = model.predict_proba(x)
    out = np.zeros((len(x), len(classes)))
    for j, cls in enumerate(model.classes_):
        out[:, classes.index(str(cls))] = raw[:, j]
    return out


class _Estimator:
    n_hand: int

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]


class EmbeddingOnly(_Estimator):
    """DINOv2 block only: impute -> scale -> optional PCA -> classifier (handcrafted columns ignored)."""

    def __init__(self, n_hand: int, classifier: str = "logistic", C: float = 1.0, gamma: Any = "scale", pca: int | None = None, seed: int = 42):
        self.n_hand, self.classifier, self.C, self.gamma, self.pca, self.seed = n_hand, classifier, C, gamma, pca, seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> "EmbeddingOnly":
        _, _, emb = _split(x, self.n_hand)
        self.pipeline_ = _block_pipeline(len(emb), emb.shape[1], classifier=self.classifier, C=self.C, gamma=self.gamma, pca=self.pca, seed=self.seed).fit(emb, np.asarray(y).astype(str))
        self.classes_ = np.asarray(self.pipeline_.classes_).astype(str)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.pipeline_.predict_proba(_split(x, self.n_hand)[2])


class ConcatHybrid(_Estimator):
    """Hybrid A: [scaled handcrafted | whitened train-fold PCA of scaled DINOv2] -> balanced logistic regression."""

    def __init__(self, n_hand: int, pca: int = 16, C: float = 0.1, seed: int = 42):
        self.n_hand, self.pca, self.C, self.seed = n_hand, pca, C, seed

    def _hand_z(self, hand: np.ndarray) -> np.ndarray:
        return self.hand_scaler_.transform(self.hand_imputer_.transform(hand))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ConcatHybrid":
        from sklearn.decomposition import PCA
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        _, hand, emb = _split(x, self.n_hand)
        y = np.asarray(y).astype(str)
        self.hand_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True).fit(hand)
        self.hand_scaler_ = StandardScaler().fit(self.hand_imputer_.transform(hand))
        self.emb_reducer_ = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                                      ("pca", PCA(n_components=int(min(self.pca, len(emb) - 1, emb.shape[1])), whiten=True, svd_solver="full", random_state=self.seed))]).fit(emb)
        z = np.concatenate([self._hand_z(hand), self.emb_reducer_.transform(emb)], axis=1)
        self.classifier_ = LogisticRegression(C=self.C, max_iter=5000, class_weight="balanced", random_state=self.seed).fit(z, y)
        self.classes_ = np.asarray(self.classifier_.classes_).astype(str)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        _, hand, emb = _split(x, self.n_hand)
        return self.classifier_.predict_proba(np.concatenate([self._hand_z(hand), self.emb_reducer_.transform(emb)], axis=1))


class _TwoBranch(_Estimator):
    """Shared code: handcrafted logistic branch + DINOv2 logistic branch with grouped train-only OOF probabilities."""

    weights = (0.0, 0.25, 0.5, 0.75, 1.0)

    def _branches(self, n_rows: int, n_hand_cols: int, n_emb_cols: int):
        hand = _block_pipeline(n_rows, n_hand_cols, classifier="logistic", C=self.C_hand, seed=self.seed)
        emb = _block_pipeline(n_rows, n_emb_cols, classifier="logistic", C=self.C_emb, pca=self.emb_pca, seed=self.seed)
        return hand, emb

    def _oof(self, groups: np.ndarray, hand: np.ndarray, emb: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        from cornea_ml.evaluate import stratified_group_folds
        classes = self.classes_.tolist()
        support = min(len(set(groups[y == cls].tolist())) for cls in classes)
        n_splits = min(self.internal_folds, support)
        if n_splits < 2:
            raise ValueError(f"Train-only OOF fusion needs >=2 duplicate groups per class; found {support}")
        oof_h = np.full((len(y), len(classes)), np.nan)
        oof_e = np.full((len(y), len(classes)), np.nan)
        for tr, va in stratified_group_folds(y, groups.astype(str), n_splits, self.seed + 1000):
            h, e = self._branches(len(tr), hand.shape[1], emb.shape[1])
            oof_h[va] = _aligned(h.fit(hand[tr], y[tr]), hand[va], classes)
            oof_e[va] = _aligned(e.fit(emb[tr], y[tr]), emb[va], classes)
        if not (np.isfinite(oof_h).all() and np.isfinite(oof_e).all()):
            raise RuntimeError("Incomplete train-only OOF probabilities")
        return oof_h, oof_e, n_splits

    def _fit_full(self, hand: np.ndarray, emb: np.ndarray, y: np.ndarray) -> None:
        self.hand_model_, self.emb_model_ = self._branches(len(y), hand.shape[1], emb.shape[1])
        self.hand_model_.fit(hand, y)
        self.emb_model_.fit(emb, y)

    def _branch_probabilities(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, hand, emb = _split(x, self.n_hand)
        classes = self.classes_.tolist()
        return _aligned(self.hand_model_, hand, classes), _aligned(self.emb_model_, emb, classes)


class ProbabilityFusion(_TwoBranch):
    """Hybrid B: p = w * p_hand + (1 - w) * p_dinov2; w chosen by macro-F1 on train-only grouped OOF probabilities."""

    def __init__(self, n_hand: int, C_hand: float = 0.1, C_emb: float = 0.1, emb_pca: int | None = None, internal_folds: int = 3, seed: int = 42):
        self.n_hand, self.C_hand, self.C_emb, self.emb_pca, self.internal_folds, self.seed = n_hand, C_hand, C_emb, emb_pca, internal_folds, seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ProbabilityFusion":
        from cornea_ml.hybrid import select_probability_fusion_weight
        groups, hand, emb = _split(x, self.n_hand)
        y = np.asarray(y).astype(str)
        self.classes_ = np.unique(y)
        oof_h, oof_e, self.internal_folds_used_ = self._oof(groups, hand, emb, y)
        self.weight_, scores = select_probability_fusion_weight(oof_h, oof_e, y, self.classes_.tolist(), self.weights)
        self.weight_scores_ = {str(k): v for k, v in scores.items()}
        self._fit_full(hand, emb, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p_hand, p_emb = self._branch_probabilities(x)
        return self.weight_ * p_hand + (1.0 - self.weight_) * p_emb


class OOFStacking(_TwoBranch):
    """Hybrid C: multinomial logistic meta-model on train-only grouped OOF branch probabilities."""

    def __init__(self, n_hand: int, C_hand: float = 0.1, C_emb: float = 0.1, emb_pca: int | None = None, C_meta: float = 1.0, internal_folds: int = 3, seed: int = 42):
        self.n_hand, self.C_hand, self.C_emb, self.emb_pca, self.C_meta, self.internal_folds, self.seed = n_hand, C_hand, C_emb, emb_pca, C_meta, internal_folds, seed

    def fit(self, x: np.ndarray, y: np.ndarray) -> "OOFStacking":
        from sklearn.linear_model import LogisticRegression
        groups, hand, emb = _split(x, self.n_hand)
        y = np.asarray(y).astype(str)
        self.classes_ = np.unique(y)
        oof_h, oof_e, self.internal_folds_used_ = self._oof(groups, hand, emb, y)
        self.meta_ = LogisticRegression(C=self.C_meta, max_iter=5000, class_weight="balanced", random_state=self.seed).fit(np.concatenate([oof_h, oof_e], axis=1), y)
        self._fit_full(hand, emb, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p_hand, p_emb = self._branch_probabilities(x)
        return _aligned(self.meta_, np.concatenate([p_hand, p_emb], axis=1), self.classes_.tolist())


FACTORIES = {"embedding_only": EmbeddingOnly, "concat_hybrid": ConcatHybrid, "probability_fusion": ProbabilityFusion, "oof_stacking": OOFStacking}


@dataclass(frozen=True)
class EmbedSpec:
    """Duck-typed cornea_ml.models.CandidateSpec so cornea_ml.evaluate.run_nested_cv can run it unchanged."""

    name: str
    parameter_grid: tuple[dict[str, Any], ...]
    backend: str
    kind: str
    n_hand: int

    def create(self, params: dict[str, Any], seed: int = 42) -> Any:
        return FACTORIES[self.kind](n_hand=self.n_hand, seed=seed, **params)


def candidate_specs(n_hand: int) -> list[EmbedSpec]:
    """Pre-declared grids (fixed before any DINOv2 result was seen)."""
    grid = lambda **axes: tuple(dict(zip(axes, values)) for values in __import__("itertools").product(*axes.values()))
    return [
        EmbedSpec("dinov2_logistic_regression", grid(classifier=["logistic"], C=[0.01, 0.1, 1.0, 10.0], pca=[None, 16]), "sklearn+dinov2", "embedding_only", n_hand),
        EmbedSpec("dinov2_linear_svm", grid(classifier=["linear_svm"], C=[0.01, 0.1, 1.0], pca=[None, 16]), "sklearn+dinov2", "embedding_only", n_hand),
        EmbedSpec("dinov2_rbf_svm", grid(classifier=["rbf_svm"], C=[1.0, 10.0], gamma=["scale"], pca=[None, 16]), "sklearn+dinov2", "embedding_only", n_hand),
        EmbedSpec("hybrid_a_concat_pca_logistic", grid(pca=[8, 16], C=[0.01, 0.1, 1.0]), "sklearn+dinov2+handcrafted", "concat_hybrid", n_hand),
        EmbedSpec("hybrid_b_oof_probability_fusion", grid(C_hand=[0.1, 1.0], C_emb=[0.1, 1.0]), "sklearn+dinov2+handcrafted", "probability_fusion", n_hand),
        EmbedSpec("hybrid_c_oof_stacking", grid(C_hand=[0.1, 1.0], C_emb=[0.1], C_meta=[0.1, 1.0]), "sklearn+dinov2+handcrafted", "oof_stacking", n_hand),
    ]
