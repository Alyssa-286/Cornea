"""Frozen foundation-model embeddings (DINOv2 S/B/L) for the synthetic benchmark and the real parents.

Each image is resized to --size (multiple of 14), embedded in 4 dihedral views (identity, rot90, hflip, vflip) and the
[CLS] token and mean patch token are averaged over views and concatenated -> 2 x hidden dims per model.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"dinov2_s": "facebook/dinov2-small", "dinov2_b": "facebook/dinov2-base", "dinov2_l": "facebook/dinov2-large"}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(path: str, size: int) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
    return x


@torch.no_grad()
def embed(model, xs: torch.Tensor) -> np.ndarray:
    views = [xs, torch.rot90(xs, 1, (2, 3)), torch.flip(xs, (3,)), torch.flip(xs, (2,))]
    acc = None
    for v in views:
        v = ((v - MEAN) / STD).cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(pixel_values=v).last_hidden_state.float()
        f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
        acc = f if acc is None else acc + f
    return (acc / len(views)).cpu().numpy()


def main() -> int:
    from transformers import AutoModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", required=True)
    ap.add_argument("--data-root", default=str(ROOT / "datasets"))
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--models", default="dinov2_s,dinov2_b,dinov2_l")
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    sd = Path(a.synth)
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    real = list(csv.DictReader(open(sd / "real_manifest.csv", encoding="utf-8")))
    keys = ["S|" + r["synth_id"] for r in syn] + ["R|" + r["image_id"] for r in real]
    paths = [str(sd / r["path"]) for r in syn] + [str(Path(a.data_root) / r["relative_path"]) for r in real]
    imgs = torch.stack([load(p, a.size) for p in paths])
    print("loaded", imgs.shape, flush=True)
    out = {}
    for name in a.models.split(","):
        model = AutoModel.from_pretrained(MODELS[name]).cuda().eval()
        feats = [embed(model, imgs[i:i + a.batch]) for i in range(0, len(imgs), a.batch)]
        out[name] = np.concatenate(feats)
        print(name, out[name].shape, flush=True)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(sd / f"embeddings_{a.size}.npz", keys=np.array(keys), **out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
