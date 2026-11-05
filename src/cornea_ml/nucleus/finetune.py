"""Transfer-learning (fine-tuning) benchmark for Nucleus images: ResNet18, EfficientNet-B0, MobileNetV3, ConvNeXt-Tiny.

Intended for the GPU node; a tiny CPU run (``--smoke``) only proves the pipeline works end to end.

Leakage rules (identical to the classical benchmark)
  * Outer folds: StratifiedGroupKFold over unique originals and leakage/specimen groups, same seeds -> same folds.
  * Epoch selection (early stopping) uses an inner group hold-out carved out of the outer-training originals only.
    The outer validation fold is predicted once, with the selected weights, and never influences training.
  * Augmentation is applied on the fly to training images only (microscopy-safe views from augment.py).
  * Validation/test images are the untouched originals (deterministic resize only).

Heads
  * ``ce``    softmax cross-entropy with inverse-frequency class weights (nominal or ordinal tasks)
  * ``coral`` CORAL (Cao et al. 2020): one shared logit + K-1 ordered biases; ordinal tasks only
  * ``corn``  CORN (Shi et al. 2023): K-1 conditional binary tasks; ordinal tasks only

Pretrained weights are read from the torch hub cache (``TORCH_HOME``); nothing is downloaded when
``CORNEA_OFFLINE=1`` (set by every Slurm script), so compute nodes never need network access.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .augment import CANONICAL_SIZE, CATALOGUE, ViewSpec, apply_view

ARCHS = ("resnet18", "efficientnet_b0", "mobilenet_v3_large", "convnext_tiny")
HEADS = ("ce", "coral", "corn")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# torchvision weight files expected in $TORCH_HOME/hub/checkpoints (staged by hpc/nucleus/scripts/stage_checkpoints.*)
WEIGHT_FILES = {
    "resnet18": "resnet18-f37072fd.pth",
    "efficientnet_b0": "efficientnet_b0_rwightman-7f5810bc.pth",
    "mobilenet_v3_large": "mobilenet_v3_large-5c1a4163.pth",
    "convnext_tiny": "convnext_tiny-983f1562.pth",
}

# Training-time augmentation draws from these views (all rigid/similarity or mild intensity; see augment.py)
ONLINE_VIEWS: tuple[ViewSpec, ...] = tuple(v for v in CATALOGUE) + (
    ViewSpec("rot_small_jitter", angle=10, brightness=0.08, contrast=0.08),
    ViewSpec("zoom_shift_noise", zoom=1.08, shift=0.03, noise=0.008),
)


@dataclass
class FinetuneConfig:
    arch: str = "resnet18"
    head: str = "ce"
    image_size: int = 224
    epochs: int = 40
    batch_size: int = 16
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    warmup_frozen_epochs: int = 3      # train the head only first, then unfreeze the backbone
    patience: int = 8                  # early stopping on inner hold-out macro-F1
    inner_holdout: float = 0.2         # fraction of outer-train groups used for epoch selection
    augment_prob: float = 0.8          # probability that a training sample gets one random view
    label_smoothing: float = 0.0
    num_workers: int = 0
    seed: int = 42
    device: str = "auto"

    def validate(self, ordinal: bool) -> None:
        if self.arch not in ARCHS:
            raise ValueError(f"arch must be one of {ARCHS}")
        if self.head not in HEADS:
            raise ValueError(f"head must be one of {HEADS}")
        if self.head in ("coral", "corn") and not ordinal:
            raise ValueError("CORAL/CORN heads need an ordered target (severity); the condition task is nominal")

    def key(self) -> str:
        return f"{self.arch}__{self.head}"


# --------------------------------------------------------------------------------------------- model
def _torch():
    import torch
    return torch


def resolve_device(pref: str = "auto") -> str:
    torch = _torch()
    pref = os.environ.get("CORNEA_DEVICE", pref) if pref == "auto" else pref
    if pref in ("auto", "cuda") or pref.startswith("cuda"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


def weights_path(arch: str) -> Path:
    torch = _torch()
    return Path(torch.hub.get_dir()) / "checkpoints" / WEIGHT_FILES[arch]


def build_backbone(arch: str, pretrained: bool = True):
    """Return (backbone producing a flat feature vector, feature dimension, weights provenance)."""
    torch = _torch()
    import torchvision.models as tvm
    ctor, wenum = {
        "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
        "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "mobilenet_v3_large": (tvm.mobilenet_v3_large, tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
        "convnext_tiny": (tvm.convnext_tiny, tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    }[arch]
    model = ctor(weights=None)
    prov: dict[str, Any] = {"arch": arch, "pretrained": False}
    if pretrained:
        path = weights_path(arch)
        if not path.is_file():
            if os.environ.get("CORNEA_OFFLINE", "0") == "1":
                raise FileNotFoundError(f"pretrained weights missing: {path}. Stage them with hpc/nucleus/scripts/stage_checkpoints.py "
                                        "on a machine with network access (compute nodes are offline).")
            wenum.get_state_dict(progress=False)  # downloads into the torch hub cache
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        prov = {"arch": arch, "pretrained": True, "weights": str(wenum), "file": path.name, "sha256": _sha256(path),
                "license": "BSD-3-Clause (torchvision); ImageNet-1k weights"}
    if arch == "resnet18":
        dim = model.fc.in_features
        model.fc = torch.nn.Identity()
    elif arch == "convnext_tiny":
        dim = model.classifier[2].in_features
        model.classifier[2] = torch.nn.Identity()
    elif arch == "efficientnet_b0":
        dim = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
    else:  # mobilenet_v3_large: keep the 1280-d hidden layer, drop the final linear
        dim = model.classifier[3].in_features
        model.classifier[3] = torch.nn.Identity()
    return model, dim, prov


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class NucleusNet:
    """Backbone + task head. A thin factory so the torch import stays lazy."""

    @staticmethod
    def create(arch: str, head: str, n_classes: int, pretrained: bool = True):
        torch = _torch()
        nn = torch.nn
        backbone, dim, prov = build_backbone(arch, pretrained)

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = backbone
                self.dropout = nn.Dropout(0.2)
                self.head_kind = head
                if head == "ce":
                    self.head = nn.Linear(dim, n_classes)
                elif head == "coral":
                    self.head = nn.Linear(dim, 1, bias=False)
                    self.coral_bias = nn.Parameter(torch.arange(n_classes - 1, 0, -1).float() / (n_classes - 1))
                else:  # corn
                    self.head = nn.Linear(dim, n_classes - 1)

            def forward(self, x):
                z = self.dropout(self.backbone(x))
                out = self.head(z)
                if self.head_kind == "coral":
                    out = out + self.coral_bias
                return out

        return _Net(), prov


# --------------------------------------------------------------------------------------------- losses / probabilities
def class_weights(y_idx: np.ndarray, k: int) -> np.ndarray:
    counts = np.bincount(y_idx, minlength=k).astype(np.float64)
    w = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / k, 0.0)
    return w.astype(np.float32)


def loss_fn(head: str, logits, y, weights, label_smoothing: float = 0.0):
    torch = _torch()
    F = torch.nn.functional
    sample_w = weights[y]
    if head == "ce":
        per = F.cross_entropy(logits, y, reduction="none", label_smoothing=label_smoothing)
        return (per * sample_w).sum() / sample_w.sum().clamp_min(1e-8)
    k1 = logits.shape[1]
    levels = (y.unsqueeze(1) > torch.arange(k1, device=y.device).unsqueeze(0)).float()  # y > j
    if head == "coral":
        per = F.binary_cross_entropy_with_logits(logits, levels, reduction="none").sum(1)
        return (per * sample_w).sum() / sample_w.sum().clamp_min(1e-8)
    # CORN: task j is trained only on samples with y >= j (conditional P(y > j | y >= j))
    total, denom = logits.new_zeros(()), logits.new_zeros(())
    for j in range(k1):
        mask = y >= j
        if mask.any():
            bce = F.binary_cross_entropy_with_logits(logits[mask, j], levels[mask, j], reduction="none")
            total = total + (bce * sample_w[mask]).sum()
            denom = denom + sample_w[mask].sum()
    return total / denom.clamp_min(1e-8)


def logits_to_proba(head: str, logits: np.ndarray) -> np.ndarray:
    """Convert head outputs to a (n, K) probability matrix that sums to 1 per row."""
    if head == "ce":
        z = logits - logits.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)
    s = 1.0 / (1.0 + np.exp(-logits))
    if head == "corn":
        s = np.cumprod(s, axis=1)                     # P(y > j) = prod_{i<=j} P(y > i | y >= i)
    gt = np.minimum.accumulate(s, axis=1)            # enforce monotone P(y > j)
    n, k1 = gt.shape
    p = np.empty((n, k1 + 1))
    p[:, 0] = 1 - gt[:, 0]
    for j in range(1, k1):
        p[:, j] = gt[:, j - 1] - gt[:, j]
    p[:, k1] = gt[:, -1]
    p = np.clip(p, 1e-9, None)
    return p / p.sum(1, keepdims=True)


# --------------------------------------------------------------------------------------------- data
def plane_to_tensor_batch(planes: list[np.ndarray], size: int):
    from .imaging import resize_plane
    torch = _torch()
    batch = np.stack([resize_plane(p, size) for p in planes])[:, None].repeat(3, axis=1)
    batch = (batch - IMAGENET_MEAN[None, :, None, None]) / IMAGENET_STD[None, :, None, None]
    return torch.from_numpy(batch.astype(np.float32))


def _augment(plane: np.ndarray, rng: np.random.Generator, prob: float) -> np.ndarray:
    if rng.random() >= prob:
        return plane
    spec = ONLINE_VIEWS[int(rng.integers(len(ONLINE_VIEWS)))]
    out, _ = apply_view(plane, spec, int(rng.integers(2**31 - 1)))
    return out


def _batches(idx: np.ndarray, bs: int, rng: np.random.Generator | None):
    order = idx.copy()
    if rng is not None:
        rng.shuffle(order)
    for s in range(0, len(order), bs):
        yield order[s:s + bs]


# --------------------------------------------------------------------------------------------- training
def inner_holdout_split(y: np.ndarray, groups: np.ndarray, tr: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Group-aware, stratified hold-out inside the outer-training indices (never touches outer validation)."""
    from sklearn.model_selection import StratifiedGroupKFold
    n_splits = max(2, int(round(1 / max(frac, 1e-3))))
    ytr, gtr = y[tr], groups[tr]
    n_groups_min = min(len(set(gtr[ytr == c])) for c in set(ytr))
    n_splits = max(2, min(n_splits, n_groups_min)) if n_groups_min >= 2 else 2
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + 7)
    fit_i, sel_i = next(cv.split(np.zeros(len(tr)), ytr, gtr))
    assert not set(gtr[fit_i]) & set(gtr[sel_i])
    return tr[fit_i], tr[sel_i]


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    f = []
    for c in range(k):
        tp = np.sum((y_true == c) & (y_pred == c)); fp = np.sum((y_true != c) & (y_pred == c)); fn = np.sum((y_true == c) & (y_pred != c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def predict_logits(model, planes: list[np.ndarray], idx: np.ndarray, cfg: FinetuneConfig, device: str) -> np.ndarray:
    torch = _torch()
    model.eval()
    out = []
    with torch.inference_mode():
        for b in _batches(idx, max(cfg.batch_size, 32), None):
            x = plane_to_tensor_batch([planes[i] for i in b], cfg.image_size).to(device)
            out.append(model(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def train_one(planes: list[np.ndarray], y_idx: np.ndarray, fit_idx: np.ndarray, sel_idx: np.ndarray | None, k: int,
              cfg: FinetuneConfig, device: str, max_epochs: int | None = None, log: Callable[[str], None] = print,
              ckpt_path: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """Train on fit_idx; if sel_idx is given, keep the epoch with the best inner macro-F1 (early stopping).

    With sel_idx=None the model trains for exactly ``max_epochs`` (final fit with the CV-chosen epoch count).
    ``ckpt_path`` enables per-epoch resume: an interrupted fold restarts from its last completed epoch.
    """
    torch = _torch()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model, prov = NucleusNet.create(cfg.arch, cfg.head, k, pretrained=True)
    model.to(device)
    w = torch.tensor(class_weights(y_idx[fit_idx], k), device=device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": model.backbone.parameters(), "lr": cfg.lr_backbone},
                             {"params": head_params, "lr": cfg.lr_head}], weight_decay=cfg.weight_decay)
    epochs = max_epochs or cfg.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    history, best = [], {"epoch": 0, "score": -1.0, "state": None}
    start_epoch = 0
    if ckpt_path and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        history, best, start_epoch = ck["history"], ck["best"], ck["epoch"]
        rng = np.random.default_rng(cfg.seed + 1000 * start_epoch)
        log(f"    resumed from epoch {start_epoch}")
    stale = 0
    if history and sel_idx is not None:
        stale = start_epoch - best["epoch"]
    for epoch in range(start_epoch, epochs):
        frozen = epoch < cfg.warmup_frozen_epochs
        for p in model.backbone.parameters():
            p.requires_grad = not frozen
        model.train()
        if frozen:
            model.backbone.eval()  # keep BatchNorm statistics fixed while the backbone is frozen
        t0, losses = time.perf_counter(), []
        for b in _batches(fit_idx, cfg.batch_size, rng):
            if len(b) < 2 and len(fit_idx) >= 2:
                continue  # BatchNorm cannot train on a single sample
            imgs = [_augment(planes[i], rng, cfg.augment_prob) for i in b]
            x = plane_to_tensor_batch(imgs, cfg.image_size).to(device)
            yt = torch.as_tensor(y_idx[b], device=device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                logits = model(x)
            loss = loss_fn(cfg.head, logits.float(), yt, w, cfg.label_smoothing)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            losses.append(float(loss.detach().cpu()))
        sched.step()
        rec = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)) if losses else None, "backbone_frozen": frozen,
               "seconds": round(time.perf_counter() - t0, 2)}
        if sel_idx is not None and len(sel_idx):
            p = logits_to_proba(cfg.head, predict_logits(model, planes, sel_idx, cfg, device))
            rec["inner_macro_f1"] = _macro_f1(y_idx[sel_idx], p.argmax(1), k)
            if rec["inner_macro_f1"] > best["score"] + 1e-9:
                best = {"epoch": epoch + 1, "score": rec["inner_macro_f1"],
                        "state": {n: t.detach().cpu().clone() for n, t in model.state_dict().items()}}
                stale = 0
            else:
                stale += 1
        history.append(rec)
        log(f"    epoch {epoch + 1:3d} loss {rec['train_loss'] if rec['train_loss'] is not None else float('nan'):.4f}"
            + (f" inner-F1 {rec['inner_macro_f1']:.3f}" if "inner_macro_f1" in rec else "") + f" ({rec['seconds']}s)")
        if ckpt_path:
            tmp = ckpt_path.with_suffix(".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                        "best": best, "epoch": epoch + 1}, tmp)
            os.replace(tmp, ckpt_path)
        if sel_idx is not None and epoch + 1 > cfg.warmup_frozen_epochs and stale >= cfg.patience:
            log(f"    early stop at epoch {epoch + 1} (best {best['epoch']})")
            break
    if sel_idx is not None and best["state"] is not None:
        model.load_state_dict(best["state"])
    info = {"history": history, "best_epoch": best["epoch"] if sel_idx is not None else epochs,
            "best_inner_macro_f1": best["score"] if sel_idx is not None else None, "weights_provenance": prov}
    return model, info


@dataclass
class FoldResult:
    seed: int
    fold: int
    val_idx: list[int]
    proba: list[list[float]]
    best_epoch: int
    best_inner_macro_f1: float | None
    history: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0


def run_cv(planes: list[np.ndarray], y: np.ndarray, groups: np.ndarray, classes: list[str], splits, cfg: FinetuneConfig,
           out_dir: Path, log: Callable[[str], None] = print) -> list[FoldResult]:
    """Run every outer fold; completed folds are written atomically and skipped on resume."""
    device = resolve_device(cfg.device)
    y_idx = np.array([classes.index(v) for v in y])
    fold_dir = out_dir / "folds"
    fold_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed, k, tr, va in splits:
        path = fold_dir / f"seed{seed}_fold{k}.json"
        if path.is_file():
            results.append(FoldResult(**json.loads(path.read_text(encoding="utf-8"))))
            log(f"  seed {seed} fold {k}: already complete (resume)")
            continue
        assert not set(groups[tr]) & set(groups[va]), "outer group leakage"
        t0 = time.perf_counter()
        fit_i, sel_i = inner_holdout_split(y_idx, groups, tr, cfg.inner_holdout, seed)
        assert not set(groups[sel_i]) & set(groups[va]) and not set(groups[fit_i]) & set(groups[va])
        log(f"  seed {seed} fold {k}: fit {len(fit_i)} / select {len(sel_i)} / validate {len(va)} originals on {device}")
        fcfg = FinetuneConfig(**{**asdict(cfg), "seed": cfg.seed + 101 * seed + k})
        model, info = train_one(planes, y_idx, fit_i, sel_i, len(classes), fcfg, device, log=log,
                                ckpt_path=fold_dir / f"seed{seed}_fold{k}.ckpt.pt")
        proba = logits_to_proba(cfg.head, predict_logits(model, planes, va, cfg, device))
        res = FoldResult(seed=seed, fold=k, val_idx=[int(i) for i in va], proba=proba.tolist(), best_epoch=info["best_epoch"],
                         best_inner_macro_f1=info["best_inner_macro_f1"], history=info["history"],
                         seconds=round(time.perf_counter() - t0, 1))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(res)), encoding="utf-8")
        os.replace(tmp, path)
        ck = fold_dir / f"seed{seed}_fold{k}.ckpt.pt"
        if ck.is_file():
            ck.unlink()  # fold finished: the resume checkpoint is no longer needed
        results.append(res)
    return results


def summarise(results: list[FoldResult], y: np.ndarray, classes: list[str], ordinal_order, ids: list[str]) -> dict[str, Any]:
    """Same structure as the classical benchmark's candidate summary so both can be compared directly."""
    from .benchmark import metrics
    fold_f1, fold_bacc, per_seed = [], [], {}
    oof_rows = []
    for r in results:
        p = np.array(r.proba)
        yt = y[r.val_idx]
        m = metrics(yt, p, classes, ordinal_order)
        fold_f1.append(m["macro_f1"]); fold_bacc.append(m["balanced_accuracy"])
        per_seed.setdefault(r.seed, []).append(r)
        for i, row in zip(r.val_idx, p):
            oof_rows.append({"image_id": ids[i], "repeat_seed": r.seed, "outer_fold": r.fold, "true": y[i],
                             "pred": classes[int(row.argmax())], **{f"p_{c}": float(v) for c, v in zip(classes, row)}})
    first = sorted(per_seed)[0]
    idx = np.concatenate([r.val_idx for r in per_seed[first]])
    proba = np.concatenate([np.array(r.proba) for r in per_seed[first]])
    pooled = metrics(y[idx], proba, classes, ordinal_order)
    seed_f1 = []
    for s, rs in per_seed.items():
        i = np.concatenate([r.val_idx for r in rs]); p = np.concatenate([np.array(r.proba) for r in rs])
        seed_f1.append(metrics(y[i], p, classes, ordinal_order)["macro_f1"])
    return {"outer_macro_f1_mean": float(np.mean(fold_f1)), "outer_macro_f1_sd": float(np.std(fold_f1, ddof=1)) if len(fold_f1) > 1 else 0.0,
            "outer_balanced_accuracy_mean": float(np.mean(fold_bacc)), "pooled_macro_f1_by_repeat": seed_f1,
            "pooled_metrics_first_repeat": pooled, "n_folds": len(results),
            "best_epochs": [r.best_epoch for r in results], "fold_seconds": [r.seconds for r in results]}, oof_rows


def load_planes(rows: list[dict[str, str]], root: Path) -> list[np.ndarray]:
    from .imaging import open_image, preprocess
    return [preprocess(open_image(root / r["relative_path"]), CANONICAL_SIZE) for r in rows]
