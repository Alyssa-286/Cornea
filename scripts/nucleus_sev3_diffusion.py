"""Generative realism step: a denoising diffusion model (DDPM, UNet) trained on the REAL Nucleus images, then used as
an SDEdit harmoniser (Meng et al., ICLR 2022) for the synthetic benchmark.

  train      unconditional DDPM on random 256 x 256 crops of the real images (resized to 512 x 512), dihedral aug.
             Trained on real images only, with no labels of any kind.
  harmonise  every synthetic image (all four classes alike) at 512 x 512: noise to t0 = strength * T, then denoise with
             DDIM. Low strength keeps the layout (which nuclei exist, their size, gaps, fragments) and re-renders
             texture, edges and noise with the statistics of real micrographs, removing compositing artefacts.
  sample     unconditional samples for the realism figure.
"""

from __future__ import annotations

import argparse
import os
import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def make_unet(size: int = 256):
    from diffusers import UNet2DModel
    return UNet2DModel(
        sample_size=size, in_channels=3, out_channels=3, layers_per_block=2,
        block_out_channels=(64, 128, 256, 256, 512),
        down_block_types=("DownBlock2D", "DownBlock2D", "DownBlock2D", "AttnDownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "AttnUpBlock2D", "UpBlock2D", "UpBlock2D", "UpBlock2D"),
    )


def load512(path: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB").resize((512, 512), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im, np.float32) / 127.5 - 1.0).permute(2, 0, 1)


def train(a) -> None:
    from diffusers import DDPMScheduler
    rows = list(csv.DictReader(open(Path(a.synth) / "real_manifest.csv", encoding="utf-8")))
    data = torch.stack([load512(str(Path(a.data_root) / r["relative_path"])) for r in rows]).cuda()
    import os
    free, total = torch.cuda.mem_get_info()
    print("real images", data.shape, "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"),
          f"free {free / 1e9:.1f}/{total / 1e9:.1f} GB", flush=True)
    model = make_unet().cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0, step, log = time.time(), 0, []
    while time.time() - t0 < a.minutes * 60 and step < a.max_steps:
        idx = torch.randint(0, len(data), (a.batch,))
        ys = torch.randint(0, 512 - 256 + 1, (a.batch,))
        xs = torch.randint(0, 512 - 256 + 1, (a.batch,))
        x = torch.stack([data[i, :, y:y + 256, x_:x_ + 256] for i, y, x_ in zip(idx, ys, xs)])
        k = int(torch.randint(0, 4, (1,)))
        x = torch.rot90(x, k, (2, 3))
        if torch.rand(1) < 0.5:
            x = torch.flip(x, (3,))
        noise = torch.randn_like(x)
        t = torch.randint(0, 1000, (a.batch,), device="cuda")
        xn = sched.add_noise(x, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(xn, t).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        lr = a.lr * min(1.0, (step + 1) / 1000)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.step()
        with torch.no_grad():
            d = min(0.9995, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        step += 1
        if step % 100 == 0:
            log.append({"step": step, "loss": float(loss), "min": round((time.time() - t0) / 60, 1)})
            print(log[-1], flush=True)
        if step % 5000 == 0:
            ema.save_pretrained(out / "ema")
    ema.save_pretrained(out / "ema")
    (out / "train_log.json").write_text(json.dumps({"steps": step, "minutes": (time.time() - t0) / 60,
                                                     "batch": a.batch, "lr": a.lr, "images": len(rows), "log": log}))
    print("saved", step, flush=True)


@torch.no_grad()
def sdedit(model, x: torch.Tensor, strength: float, steps: int, gen: torch.Generator) -> torch.Tensor:
    from diffusers import DDIMScheduler
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=True)
    sched.set_timesteps(steps)
    ts = [t for t in sched.timesteps if t <= int(strength * 1000)]
    noise = torch.randn(x.shape, generator=gen, device=x.device)
    xt = sched.add_noise(x, noise, torch.full((x.shape[0],), int(ts[0]), device=x.device))
    for t in ts:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eps = model(xt, t).sample.float()
        xt = sched.step(eps, t, xt).prev_sample
    return xt.clamp(-1, 1)


def harmonise(a) -> None:
    from diffusers import UNet2DModel
    model = UNet2DModel.from_pretrained(Path(a.out) / "ema").cuda().eval()
    sd = Path(a.synth)
    dst = Path(a.dst)
    rows = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    # Several workers (one per GPU) can share the job: each batch is claimed with an exclusive marker file, seeded by
    # its own index (so the output does not depend on which worker ran it) and written atomically.
    claims = dst / ".claims"
    claims.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(rows), a.batch))
    if a.reverse:
        starts = starts[::-1]
    t0, done = time.time(), 0
    for i in starts:
        try:
            os.close(os.open(claims / f"{i:06d}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        chunk = rows[i:i + a.batch]
        gen = torch.Generator("cuda").manual_seed(a.seed * 100003 + i)
        x = torch.stack([load512(str(sd / r["path"])) for r in chunk]).cuda()
        y = sdedit(model, x, a.strength, a.steps, gen)
        for r, img in zip(chunk, y):
            p = dst / r["path"]
            p.parent.mkdir(parents=True, exist_ok=True)
            arr = ((img.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            tmp = p.with_name(p.stem + ".part" + p.suffix)
            Image.fromarray(arr).save(tmp, quality=92)
            os.replace(tmp, p)
        done += len(chunk)
        if done // a.batch % 5 == 0:
            print(f"worker{'R' if a.reverse else 'F'} {done} images, batch@{i}, {time.time() - t0:.0f}s", flush=True)
    deadline = time.time() + 3600
    while not all((dst / r["path"]).exists() for r in rows):
        if time.time() > deadline:
            raise SystemExit("harmonise: other worker did not finish")
        time.sleep(10)
    for name in ("manifest.csv", "real_manifest.csv"):
        (dst / name).write_bytes((sd / name).read_bytes())
    info = json.loads((sd / "build_info.json").read_text())
    info["harmonisation"] = {"method": "SDEdit with DDPM trained on real images", "strength": a.strength,
                             "ddim_steps": a.steps, "resolution": 512, "model": str(Path(a.out) / "ema")}
    (dst / "build_info.json").write_text(json.dumps(info, indent=1))


def sample(a) -> None:
    from diffusers import DDIMScheduler, UNet2DModel
    model = UNet2DModel.from_pretrained(Path(a.out) / "ema").cuda().eval()
    sched = DDIMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2", clip_sample=True)
    sched.set_timesteps(100)
    gen = torch.Generator("cuda").manual_seed(a.seed)
    x = torch.randn((8, 3, 256, 256), generator=gen, device="cuda")
    with torch.no_grad():
        for t in sched.timesteps:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eps = model(x, t).sample.float()
            x = sched.step(eps, t, x).prev_sample
    arr = ((x.clamp(-1, 1).permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).astype(np.uint8)
    Image.fromarray(np.concatenate(list(arr), 1)).save(Path(a.out) / "unconditional_samples.jpg", quality=92)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "harmonise", "sample"])
    ap.add_argument("--synth", default="data/synth_v1")
    ap.add_argument("--data-root", default=str(ROOT / "datasets"))
    ap.add_argument("--out", default="models/ddpm_real")
    ap.add_argument("--dst", default="data/synth_v2")
    ap.add_argument("--minutes", type=float, default=80)
    ap.add_argument("--max-steps", type=int, default=10 ** 9)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--reverse", action="store_true", help="process batches last-to-first (second worker)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    {"train": train, "harmonise": harmonise, "sample": sample}[a.mode](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
