"""Figures for the four-class Nucleus severity study (run where the data and results live).

  fig_examples_<ds>.png       real parent + Control / Mild / Moderate / Severe for 4 parents (40X and 63X)
  fig_v1_vs_v2.png            the same synthetic image before / after diffusion harmonisation
  fig_model_comparison.png    macro-F1 (fold mean ± SD) of every candidate, both datasets
  fig_confusion_<model>.png   confusion matrix of the selected model
  fig_real_check.png          predicted grade distribution on the untouched real images (out-of-fold)
  fig_domain_shift.png        cross-magnification / cross-condition macro-F1
  fig_ddpm_samples.png        unconditional DDPM samples (copied)
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CLASSES = ["Control", "Mild", "Moderate", "Severe"]
COL = {"Control": "#22c55e", "Mild": "#facc15", "Moderate": "#fb923c", "Severe": "#ef4444"}


def show(path, size=360):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC)
    a = np.asarray(im, np.float32) / 255.0
    return np.clip(a / max(np.percentile(a[..., 2], 99.5), 1e-3), 0, 1)


def examples(sd: Path, data_root: Path, out: Path, parents: list[str]) -> None:
    syn = list(csv.DictReader(open(sd / "manifest.csv", encoding="utf-8")))
    real = {r["image_id"]: r for r in csv.DictReader(open(sd / "real_manifest.csv", encoding="utf-8"))}
    fig, ax = plt.subplots(len(parents), 5, figsize=(15, 3.1 * len(parents)))
    for i, pid in enumerate(parents):
        ax[i, 0].imshow(show(data_root / real[pid]["relative_path"]))
        ax[i, 0].set_title(f"REAL ({real[pid]['source_condition']}, {real[pid]['magnification']})", fontsize=9)
        for j, c in enumerate(CLASSES, 1):
            r = next(r for r in syn if r["parent_id"] == pid and r["label"] == c and r["variant"] == "0")
            ax[i, j].imshow(show(sd / r["path"]))
            f = json.loads(r["fates"])
            ax[i, j].set_title(f"{c}  (lost {f.get('loss', 0)}, pyk {f.get('pyk', 0)}, frag {f.get('frag', 0)})",
                               fontsize=9, color=COL[c])
    for a in ax.ravel():
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"fig_examples_{sd.name}.png", dpi=110)
    plt.close(fig)


def v1_vs_v2(v1: Path, v2: Path, out: Path, parent: str) -> None:
    syn = list(csv.DictReader(open(v1 / "manifest.csv", encoding="utf-8")))
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.6))
    for j, c in enumerate(CLASSES):
        r = next(r for r in syn if r["parent_id"] == parent and r["label"] == c and r["variant"] == "0")
        for i, d in enumerate((v1, v2)):
            ax[i, j].imshow(show(d / r["path"], 400)[100:300, 100:300])
            ax[i, j].set_title(f"{c} · {'mechanism only (v1)' if i == 0 else 'DDPM-harmonised (v2)'}", fontsize=9)
            ax[i, j].axis("off")
    fig.tight_layout()
    fig.savefig(out / "fig_v1_vs_v2.png", dpi=110)
    plt.close(fig)


def comparison(results: Path, out: Path) -> None:
    rows = []
    for ds in ("v1", "v2"):
        b = results / ds / "classical" / "benchmark.json"
        if b.is_file():
            for k, r in json.loads(b.read_text()).items():
                if r.get("fold_mean"):
                    rows.append((ds, k, *r["fold_mean"]["macro_f1"]))
        groups: dict[str, list] = {}
        for f in sorted((results / ds / "finetune").glob("*.json")):
            r = json.loads(f.read_text())
            groups.setdefault(r["model"].split("__cvseed")[0], []).append(r["fold_mean"]["macro_f1"])
        for name, ms in groups.items():  # CV repeats pooled, as in the report table
            m = np.array([x[0] for x in ms])
            s = np.array([x[1] for x in ms])
            label = "finetune_" + name + (" †" if "__lr" in name or name.startswith("convnext_small") else "")
            rows.append((ds, label, float(m.mean()), float(np.sqrt((s ** 2).mean() + m.var()))))
    if not rows:
        return
    names = sorted({r[1] for r in rows}, key=lambda n: -max(r[2] for r in rows if r[1] == n))
    fig, ax = plt.subplots(figsize=(10, 0.38 * len(names) + 1.5))
    y = np.arange(len(names))
    for k, (ds, colr) in enumerate((("v1", "#64748b"), ("v2", "#2563eb"))):
        vals = [next(((m, s) for d, n, m, s in rows if d == ds and n == nm), (np.nan, 0)) for nm in names]
        ax.barh(y + (k - 0.5) * 0.38, [v[0] for v in vals], 0.36, xerr=[v[1] for v in vals], color=colr,
                label={"v1": "mechanism-synthesised (v1)", "v2": "+ DDPM harmonised (v2)"}[ds], capsize=2)
    ax.set_yticks(y, names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0.2, 1.0)
    ax.set_xlabel("macro-F1 (grouped outer folds, mean ± SD)")
    ax.axvline(0.25, color="k", ls=":", lw=0.8)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_model_comparison.png", dpi=120)
    plt.close(fig)


def confusion(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if i == j else "black")
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (synthetic grade)")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--selected", default="", help="path to the selected model's result json (finetune) ")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parents = ["aeaec093b808069a", "29d4f1bd42319a4a", "fcb23bf06831afe7", "b0deb587911b77cd"]
    for ds in ("data/synth_v1", "data/synth_v2"):
        if Path(ds, "manifest.csv").is_file():
            examples(Path(ds), Path(a.data_root), out, parents)
    if Path("data/synth_v2/manifest.csv").is_file():
        v1_vs_v2(Path("data/synth_v1"), Path("data/synth_v2"), out, "29d4f1bd42319a4a")
    comparison(Path(a.results), out)
    if a.selected:
        r = json.loads(Path(a.selected).read_text())
        confusion(r["confusion"], f"{r['model']} · out-of-fold", out / "fig_confusion_selected.png")
        counts = r["real_pred_counts"]
        fig, ax = plt.subplots(figsize=(4.6, 3))
        ax.bar(CLASSES, counts, color=[COL[c] for c in CLASSES])
        ax.set_title("Untouched real micrographs, out-of-fold prediction", fontsize=9)
        for i, v in enumerate(counts):
            ax.text(i, v, str(v), ha="center", va="bottom")
        fig.tight_layout()
        fig.savefig(out / "fig_real_check.png", dpi=120)
        plt.close(fig)
    for ds in ("v1", "v2"):
        f = Path(a.results) / ds / "domain_shift.json"
        if f.is_file():
            d = json.loads(f.read_text())
            splits, models = list(d), list(next(iter(d.values())))
            fig, ax = plt.subplots(figsize=(8, 3.4))
            w = 0.8 / len(models)
            for k, m in enumerate(models):
                ax.bar(np.arange(len(splits)) + k * w, [d[s][m]["macro_f1"] for s in splits], w, label=m)
            ax.set_xticks(np.arange(len(splits)) + 0.4 - w / 2, splits, fontsize=8)
            ax.set_ylim(0, 1)
            ax.set_ylabel("macro-F1")
            ax.legend(fontsize=8)
            ax.set_title(f"Domain shift ({ds})", fontsize=9)
            fig.tight_layout()
            fig.savefig(out / f"fig_domain_shift_{ds}.png", dpi=120)
            plt.close(fig)
    s = Path("models/ddpm_real/unconditional_samples.jpg")
    if s.is_file():
        shutil.copy(s, out / "fig_ddpm_unconditional_samples.jpg")
    print("figures in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
