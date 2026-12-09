"""Fine-tuned CNN / ViT four-class severity models on the synthetic Nucleus benchmark (GPU).

Backbones (timm, ImageNet / LVD-142M pretrained): convnext_tiny, efficientnet_b0, vit_small_patch14_dinov2.
Heads: 'ce' (softmax cross-entropy) or 'corn' (CORN ordinal regression, Shi et al. 2023: K-1 conditional binary tasks,
rank-consistent). Folds: StratifiedGroupKFold(5, shuffle, random_state=0) on the parent leakage groups - the same
outer folds as repeat 0 of nucleus_sev3_benchmark.py. Real parents are predicted by the fold model that did not see them.
--final trains one model on all synthetic images and saves it for export.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
ARCH = {"convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k", "efficientnet_b0": "efficientnet_b0.ra_in1k",
        "vit_s_dinov2": "vit_small_patch14_dinov2.lvd142m", "convnext_small": "convnext_small.fb_in22k_ft_in1k"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(path, size):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, np.uint8).copy()).permute(2, 0, 1)


def build(arch, head, size):
    import timm
    kw = {"img_size": size} if arch == "vit_s_dinov2" else {}
    return timm.create_model(ARCH[arch], pretrained=True, num_classes=3 if head == "corn" else 4, **kw)


def corn_loss(logits, y):
    loss, n = 0.0, 0
    for k in range(logits.shape[1]):
        m = y >= k
        if m.any():
            loss = loss + F.binary_cross_entropy_with_logits(logits[m, k], (y[m] > k).float(), reduction="sum")
            n += int(m.sum())
    return loss / max(n, 1)


def to_probs(logits, head):
    if head == "ce":
        return logits.float().softmax(1)
    c = torch.cumprod(torch.sigmoid(logits.float()), 1)
    return torch.stack([1 - c[:, 0], c[:, 0] - c[:, 1], c[:, 1] - c[:, 2], c[:, 2]], 1).clamp(min=0)


def augment(x):
    # x: uint8 B,3,H,W on GPU -> float normalised; dihedral + gamma/gain jitter + light noise
    x = x.float() / 255.0
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(1) < 0.5:
        x = torch.flip(x, (3,))
    b = x.shape[0]
    gamma = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    gain = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    x = (x.clamp(1e-4, 1) ** gamma * gain + torch.randn_like(x) * 0.01).clamp(0, 1)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def predict(model, X, head, bs=32):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].cuda().float() / 255.0
        acc = 0
        for v in (x, torch.rot90(x, 1, (2, 3)), torch.flip(x, (3,)), torch.flip(x, (2,))):
            v = (v - MEAN.cuda()) / STD.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + to_probs(model(v), head)
        out.append((acc / 4).cpu())
    return torch.cat(out).numpy()


def train_one(arch, head, X, y, epochs, size, lr, seed):
    torch.manual_seed(seed)
    model = build(arch, head, size).cuda()
    params = [{"params": [p for n, p in model.named_parameters() if not n.startswith(("head", "classifier"))],
               "lr": lr},
              {"params": [p for n, p in model.named_parameters() if n.startswith(("head", "classifier"))],
               "lr": lr * 10}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    bs = 32
    steps = epochs * int(np.ceil(len(X) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr * 10], total_steps=steps, pct_start=0.1)
    yt = torch.as_tensor(y)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb = augment(X[idx].cuda(non_blocking=True))
            yb = yt[idx].cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
            loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.05) if head == "ce" else \
                corn_loss(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return model


def metrics(y, p):
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=range(4)),
            "balanced_accuracy": balanced_accuracy_score(y, p),
            "qwk": cohen_kappa_score(y, p, weights="quadratic", labels=range(4)),
            "mae_grades": float(np.mean(np.abs(y - p))),
            "per_class_f1": f1_score(y, p, average=None, labels=range(4)).round(4).tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets"))
    ap.add_argument("--arch", required=True, choices=list(ARCH))
    ap.add_argument("--head", default="ce", choices=["ce", "corn"])
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tag-suffix", default="", help="appended to the result name for recipe variants, e.g. __lr1e-3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv-seed", type=int, default=0, help="outer-fold shuffle seed (0 = the benchmark's repeat 0)")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--exclude-parents", default="", help="comma-separated parent image_ids whose leakage groups are "
                                                           "held out of --final training (demo / external check)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    sd, out = Path(a.synth), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    real = list(csv.DictReader(open(sd / "real_manifest.csv", encoding="utf-8")))
    t0 = time.time()
    X = torch.stack([load(str(sd / r["path"]), a.size) for r in syn])
    Xr = torch.stack([load(str(Path(a.data_root) / r["relative_path"]), a.size) for r in real])
    y = np.array([int(r["label_ordinal"]) for r in syn])
    groups = np.array([r["leakage_group"] for r in syn])
    rgroups = np.array([r["leakage_group"] for r in real])
    strat = np.array([r["magnification"] for r in syn])
    tag = f"{a.arch}__{a.head}{a.tag_suffix}" + (f"__cvseed{a.cv_seed}" if a.cv_seed else "")
    if a.final:
        ex = set(a.exclude_parents.split(",")) - {""}
        ex_groups = {r["leakage_group"] for r in syn if r["parent_id"] in ex}
        keep = np.array([g not in ex_groups for g in groups])
        print("final training on", int(keep.sum()), "images; held-out groups", sorted(ex_groups), flush=True)
        model = train_one(a.arch, a.head, X[torch.as_tensor(keep)], y[keep], a.epochs, a.size, a.lr, 0)
        torch.save({"state_dict": model.state_dict(), "arch": a.arch, "timm_name": ARCH[a.arch], "head": a.head,
                    "size": a.size, "classes": ["Control", "Mild", "Moderate", "Severe"],
                    "held_out_parents": sorted(ex), "held_out_groups": sorted(ex_groups),
                    "training_images": int(keep.sum()), "epochs": a.epochs, "lr": a.lr}, out / f"{tag}_final.pt")
        pr = predict(model, Xr, a.head)
        (out / f"{tag}_final_real_preds.json").write_text(json.dumps(
            {r["image_id"]: p.round(4).tolist() for r, p in zip(real, pr)}))
        print("final saved", round(time.time() - t0), "s; real Control rate", float((pr.argmax(1) == 0).mean()))
        return 0
    oof = np.zeros((len(y), 4))
    real_p = np.zeros((len(real), 4))
    folds = []
    for fi, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=a.cv_seed).split(X, strat, groups)):
        model = train_one(a.arch, a.head, X[tr], y[tr], a.epochs, a.size, a.lr, fi + 100 * a.cv_seed)
        oof[te] = predict(model, X[te], a.head)
        held = np.isin(rgroups, np.unique(groups[te]))
        real_p[held] = predict(model, Xr[held], a.head)
        folds.append(metrics(y[te], oof[te].argmax(1)))
        print(tag, "fold", fi, {k: round(v, 3) for k, v in folds[-1].items() if k != "per_class_f1"},
              f"{time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    pred = oof.argmax(1)
    rp = real_p.argmax(1)
    res = {"model": tag, "pooled": metrics(y, pred),
           "fold_mean": {k: [float(np.mean([f[k] for f in folds])), float(np.std([f[k] for f in folds]))]
                         for k in ("accuracy", "macro_f1", "balanced_accuracy", "qwk", "mae_grades")},
           "confusion": confusion_matrix(y, pred, labels=range(4)).tolist(),
           "real_pred_counts": np.bincount(rp, minlength=4).tolist(), "real_control_rate": float((rp == 0).mean()),
           "epochs": a.epochs, "size": a.size, "lr": a.lr, "seconds": round(time.time() - t0, 1)}
    (out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"{tag}_oof.npz", oof=oof, y=y, real=real_p)
    print(json.dumps({k: res[k] for k in ("fold_mean", "real_control_rate", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
