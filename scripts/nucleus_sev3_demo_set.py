"""Demo images for CorneaScope's four-class severity tab, from real parents HELD OUT of the exported model.

For each held-out parent: the untouched real image plus one synthetic Control / Mild / Moderate / Severe variant
(fresh seed, same generator as the benchmark; optional SDEdit harmonisation with the trained DDPM). Writes
<out>/<class>/<parent>__<class>.jpg, <out>/real/<filename>, <out>/demo_manifest.csv and a README.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cornea_ml.nucleus.severity_rules import segment  # noqa: E402
from cornea_ml.nucleus.synth import CLASSES, acquisition_jitter, sample_params, synthesize  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents", required=True)
    ap.add_argument("--grades", default=str(ROOT / "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv"))
    ap.add_argument("--data-root", default=str(ROOT / "datasets"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--ddpm", default="", help="models/ddpm_real to apply SDEdit harmonisation (as in synth_v2)")
    ap.add_argument("--strength", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=99)
    a = ap.parse_args()
    ids = a.parents.split(",")
    rows = {r["image_id"]: r for r in csv.DictReader(open(a.grades, encoding="utf-8"))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = []
    for pid in ids:
        r = rows[pid]
        src = Path(a.data_root) / r["relative_path"]
        (out / "real").mkdir(exist_ok=True)
        shutil.copy(src, out / "real" / f"REAL_{r['filename']}")
        recs.append({"file": f"real/REAL_{r['filename']}", "parent": pid, "kind": "real (untouched)",
                     "expected": "Control (no measurable damage in the real image)", "params": ""})
        img = np.asarray(Image.open(src).convert("RGB"), np.float32) / 255.0
        labels = segment(img[..., 2]).labels
        for ci, cls in enumerate(CLASSES):
            rng = np.random.default_rng([a.seed, ci, int(pid[:8], 16)])
            prm = sample_params(cls, rng)
            syn, rec = synthesize(img, prm, rng, labels=labels)
            syn = acquisition_jitter(syn, rng)
            (out / cls).mkdir(exist_ok=True)
            name = f"{cls}/{Path(r['filename']).stem}__{cls}.jpg"
            Image.fromarray((syn * 255 + 0.5).astype(np.uint8)).save(out / name, quality=92)
            recs.append({"file": name, "parent": pid, "kind": "synthetic", "expected": cls,
                         "params": json.dumps(rec["params"])})
    if a.ddpm:
        import torch
        from diffusers import UNet2DModel
        sys.path.insert(0, str(ROOT / "scripts"))
        from nucleus_sev3_diffusion import load512, sdedit
        model = UNet2DModel.from_pretrained(Path(a.ddpm) / "ema").cuda().eval()
        gen = torch.Generator("cuda").manual_seed(a.seed)
        for rec in recs:
            if rec["kind"] != "synthetic":
                continue
            x = load512(str(out / rec["file"]))[None].cuda()
            y = sdedit(model, x, a.strength, 50, gen)[0]
            arr = ((y.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).save(out / rec["file"], quality=92)
            rec["kind"] = "synthetic + diffusion harmonised"
    with open(out / "demo_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    (out / "README.md").write_text(
        "# Four-class severity demo images\n\n"
        "Parents (real DAPI micrographs) were HELD OUT of the exported AI severity model: the model never saw these "
        "micrographs or any synthetic variant of them.\n\n"
        "* `real/` untouched originals (expected call: Control, no measurable damage)\n"
        "* `Control/ Mild/ Moderate/ Severe/` synthetic damage at the named grade (mechanism-based generator"
        + (", diffusion-harmonised" if a.ddpm else "") + "); parameters in `demo_manifest.csv`\n\n"
        "Synthetic images are for demonstration and benchmarking only; they are not real damaged tissue.\n")
    print("demo images:", len(recs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
