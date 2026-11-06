"""Build a self-contained HTML gallery of HELD-OUT (out-of-fold) predictions for a Nucleus run.

Each image is shown with its true label and the prediction made while that image was outside the training fold
(majority vote over the 3 CV repeats; mean probability). This is the honest way to inspect model behaviour: predictions
on training images (e.g. the bundle's sample_inputs) are in-sample and look near-perfect.

  python scripts/nucleus_oof_gallery.py runs_hpc/nucleus_condition_20261106T033329Z --out runs/nucleus_oof_gallery.html
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "datasets" / "Nucleus" / "manifests" / "nucleus_image_manifest.csv"


def thumb(rel: str, size: int = 150) -> str:
    im = Image.open(ROOT / "datasets" / rel).convert("RGB")
    im = ImageOps.autocontrast(im, cutoff=0.5)
    im.thumbnail((size, size))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return base64.b64encode(b.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "nucleus_oof_gallery.html")
    a = ap.parse_args()
    run = a.run if a.run.is_absolute() else ROOT / a.run
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    classes = metrics["classes"]
    task = metrics["task"]
    with (run / "oof_predictions_selected.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    with MANIFEST.open(encoding="utf-8") as fh:
        man = {r["image_id"]: r for r in csv.DictReader(fh)}
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["image_id"]].append(r)
    items = []
    for iid, rs in by.items():
        m = man[iid]
        pred, votes = Counter(r["pred"] for r in rs).most_common(1)[0]
        prob = {c: sum(float(r["p_" + c]) for r in rs) / len(rs) for c in classes}
        items.append({"file": m["filename"], "mag": m["magnification"], "true": rs[0]["true"], "pred": pred,
                      "votes": f"{votes}/{len(rs)}", "prob": prob, "img": thumb(m["relative_path"])})
    order = {c: i for i, c in enumerate(classes)}
    items.sort(key=lambda o: (order[o["true"]], o["true"] == o["pred"], o["file"]))
    n_ok = sum(o["true"] == o["pred"] for o in items)
    sel = metrics["selected"]
    cards = []
    for o in items:
        ok = o["true"] == o["pred"]
        bars = "".join(
            f'<div class="bar"><span>{html.escape(c)}</span><i style="width:{o["prob"][c] * 100:.0f}%"></i>'
            f'<b>{o["prob"][c]:.2f}</b></div>' for c in classes)
        cards.append(
            f'<div class="card {"ok" if ok else "bad"}" data-ok="{int(ok)}" data-true="{html.escape(o["true"])}">'
            f'<img src="data:image/jpeg;base64,{o["img"]}" alt="{html.escape(o["file"])}">'
            f'<div class="meta"><div class="fn">{html.escape(o["file"])} · {o["mag"]}</div>'
            f'<div>True: <b>{html.escape(o["true"])}</b></div>'
            f'<div>Predicted: <b class="p">{html.escape(o["pred"])}</b> <span class="v">({o["votes"]} repeats)</span></div>'
            f'{bars}</div></div>')
    title = "Nucleus held-out predictions"
    notice = ("Experimental-CONDITION pilot (Control / Hypo / Hypo+Met / Met). NOT severity: no Control/Mild/Moderate/Severe "
              "model exists because no expert severity grades exist yet.") \
        if list(classes) != ["Control", "Mild", "Moderate", "Severe"] else f"Four-class severity ({task})."
    filt = "".join(f'<button onclick="f(\'{html.escape(c)}\')">{html.escape(c)}</button>' for c in classes)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#e3e2dc;--ok:#1d7a4f;--bad:#b3261e;--bar:#3b6fb6}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1b1b1a;--fg:#ececea;--mut:#a5a5a0;--card:#262624;--line:#3a3a37;--ok:#5cc28f;--bad:#f2867e;--bar:#7aa7e6}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif}}
h1{{font-size:20px;font-weight:600;margin:0 0 4px}} .n{{color:var(--mut);margin:0 0 12px;max-width:900px}}
.warn{{border:1px solid var(--bad);color:var(--bad);padding:8px 12px;border-radius:8px;margin:0 0 12px;max-width:900px}}
button{{font:inherit;padding:4px 10px;margin:0 6px 6px 0;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}}
.card{{display:flex;gap:10px;background:var(--card);border:1px solid var(--line);border-left:5px solid var(--ok);border-radius:0;padding:8px}}
.card.bad{{border-left-color:var(--bad)}} .card.bad .p{{color:var(--bad)}} .card.ok .p{{color:var(--ok)}}
img{{width:110px;height:110px;object-fit:cover;flex:none}} .meta{{min-width:0;flex:1;font-size:13px}}
.fn{{color:var(--mut);font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}} .v{{color:var(--mut);font-size:12px}}
.bar{{display:grid;grid-template-columns:62px 1fr 34px;align-items:center;gap:4px;font-size:11px;color:var(--mut)}}
.bar i{{height:6px;background:var(--bar);display:block}} .bar b{{font-weight:500;text-align:right}}
</style></head><body>
<h1>{title}</h1>
<div class="warn">{html.escape(notice)}</div>
<p class="n">Model: {html.escape(sel.get("feature_set", ""))} / {html.escape(sel.get("model", ""))}.
Each prediction was made while the image (and its duplicate family) was <b>outside</b> the training fold. Correct: {n_ok}/{len(items)}.
Green = correct, red = wrong. Bars = mean class probability over 3 repeats. Thumbnails are auto-contrasted for display.</p>
<div><button onclick="f('all')">All</button><button onclick="f('wrong')">Wrong only</button>{filt}</div>
<div class="grid" id="g">{"".join(cards)}</div>
<script>function f(k){{document.querySelectorAll('.card').forEach(c=>{{c.style.display=(k==='all'||(k==='wrong'&&c.dataset.ok==='0')||c.dataset.true===k)?'':'none'}})}}</script>
</body></html>"""
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page, encoding="utf-8")
    print(f"{len(items)} images ({n_ok} correct) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
