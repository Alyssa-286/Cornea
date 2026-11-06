"""Provisional (research-derived) four-class severity grading of every unique Nucleus original.

  python scripts/nucleus_provisional_grading.py
Outputs:
  reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv              one row per unique original (81)
  reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/overlays/<image_id>.jpg   segmentation overlays
  reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/grade_<GRADE>.jpg     contact sheets grouped by provisional grade
  reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/index.html            review report for the supervising expert
  reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json         all measurements + reference statistics

Rules: src/cornea_ml/nucleus/severity_rules.py; protocol: docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md.
Grades are PROVISIONAL and require expert review. Experimental condition is never used as a grade; the untreated
Control series is used only as the reference distribution for the scale-free indicators (leave-one-out for its members).
"""

from __future__ import annotations

import base64
import csv
import html
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import severity_rules as sr  # noqa: E402

NUC = ROOT / "datasets" / "Nucleus"
OUT_CSV = ROOT / "reports" / "NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv"
VIS = ROOT / "reports" / "NUCLEUS_SEVERITY_VISUAL_REVIEW"
REFERENCE_CONDITION = "Control"
LIT = ("Hoechst/DAPI nuclear counting as ECD surrogate (Ninotta 2026 doi:10.1038/s41598-026-35103-6; Sagnial 2025 "
       "doi:10.1038/s41598-025-91512-z); JCS ECD bands (Kinoshita 2014 PMID 24640787) information only; cell loss, "
       "polymegathism/pleomorphism and cell-free areas as damage signs (Li 2025 doi:10.1038/s41746-025-02239-0); "
       "nuclear condensation/fragmentation in endothelial apoptosis (Cho 1999 PMID 10102288); indicator cut-offs are "
       "PROJECT-SPECIFIC (not published)")
FIELDS = ["image_id", "filename", "relative_path", "original_hash", "leakage_group", "specimen_id", "source_condition",
          "stain_or_channel", "magnification", "pixel_size_um", "image_quality", "nuclei_count",
          "calibrated_nuclear_density", "cell_count", "calibrated_ECD", "mean_cell_area", "cell_area_CV", "hexagonality",
          "cell_free_area_percentage", "nuclear_abnormality_metrics", "junction_integrity", "grading_features_available",
          "provisional_grade", "candidate_grade", "confidence", "insufficient_evidence", "damage_points",
          "class_probabilities_rule_derived", "grading_rationale", "literature_basis", "rubric_version",
          "Mam_review_status"]


def read_csv(p: Path) -> list[dict[str, str]]:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    manifest = read_csv(NUC / "manifests" / "nucleus_image_manifest.csv")
    labels = {r["image_id"]: r for r in read_csv(NUC / "annotations" / "nucleus_labels.csv")}
    czi = {}
    czi_path = NUC / "manifests" / "nucleus_czi_metadata.csv"
    if czi_path.is_file():
        for r in read_csv(czi_path):
            if r.get("image_id") and r["pixel_size_um_x"]:
                czi.setdefault(r["image_id"], float(r["pixel_size_um_x"]))
    rows = [r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative"]
    (VIS / "overlays").mkdir(parents=True, exist_ok=True)

    measured = {}
    for i, r in enumerate(rows, 1):
        px = czi.get(r["image_id"])
        try:
            m = sr.assess(ROOT / "datasets" / r["relative_path"], px, r["standard_export"] == "True")
        except Exception as exc:  # unreadable export
            m = {"insufficient_reasons": [f"could not analyse: {exc}"], "nuclei_count": 0}
        seg = m.pop("_seg", None)
        if seg is not None:
            sr.overlay(seg).save(VIS / "overlays" / f"{r['image_id']}.jpg", quality=88)
        m["_id"] = r["image_id"]
        measured[r["image_id"]] = m
        print(f"[{i}/{len(rows)}] {r['filename']}: nuclei {m.get('nuclei_count')} "
              f"{'INSUFFICIENT' if m['insufficient_reasons'] else ''}", flush=True)

    ref_pool = [measured[r["image_id"]] for r in rows
                if r["condition"] == REFERENCE_CONDITION and not measured[r["image_id"]]["insufficient_reasons"]]
    if len(ref_pool) < 5:
        print("too few reference images", file=sys.stderr)
        return 1
    full_ref = sr.build_reference(ref_pool)
    out_rows, feats_json = [], {}
    for r in rows:
        iid = r["image_id"]
        m = measured[iid]
        lab = labels.get(iid, {})
        quality = "good" if not m["insufficient_reasons"] else "insufficient: " + "; ".join(m["insufficient_reasons"])
        if m.get("focus_score", 99) < 0.5 and not m["insufficient_reasons"]:
            quality = "low focus"
        ref = sr.build_reference(ref_pool, exclude=iid) if r["condition"] == REFERENCE_CONDITION else full_ref
        g = sr.grade(m, ref) if m.get("nuclei_count", 0) >= 3 and "spacing_index" in m else None
        insufficient = bool(m["insufficient_reasons"])
        grade = sr.INSUFFICIENT if insufficient or g is None else g["provisional_grade"]
        candidate = g["provisional_grade"] if g else ""
        conf = 0.0 if g is None else (min(g["confidence"], 0.3) if insufficient else g["confidence"])
        if quality == "low focus" and g:
            conf = round(min(conf, 0.5), 2)
        nuc_abn = {k: round(float(m[k]), 4) for k in ("area_cv", "irregular_fraction", "condensed_fraction", "fragment_ratio")
                   if k in m}
        rationale = []
        if insufficient:
            rationale.append("INSUFFICIENT: " + "; ".join(m["insufficient_reasons"]))
        if g:
            rationale.append(f"{g['damage_points']} damage points vs untreated-control reference "
                             f"(n={ref.n}{', leave-one-out' if r['condition'] == REFERENCE_CONDITION else ''})")
            rationale.append("abnormal: " + ("; ".join(g["reasons"]) if g["reasons"] else "none"))
        if "jcs_ecd_band_information_only" in m:
            rationale.append(f"calibrated nuclear density {m['calibrated_nuclear_density_per_mm2']:.0f}/mm2 -> JCS "
                             f"{m['jcs_ecd_band_information_only']} (information only: human clinical thresholds)")
        row = {
            "image_id": iid, "filename": r["filename"], "relative_path": r["relative_path"], "original_hash": r["sha256"],
            "leakage_group": r["leakage_group"], "specimen_id": lab.get("specimen_id", "") or "unknown",
            "source_condition": r["condition"], "stain_or_channel": "DAPI (nuclear stain; blue channel of 3-channel export; "
            "no junction/actin channel in this export)", "magnification": r["magnification"] or "unknown",
            "pixel_size_um": f"{czi[iid]:.4f}" if iid in czi else "unknown (no CZI metadata)",
            "image_quality": quality, "nuclei_count": m.get("nuclei_count", 0),
            "calibrated_nuclear_density": f"{m['calibrated_nuclear_density_per_mm2']:.0f}"
            if "calibrated_nuclear_density_per_mm2" in m else "not calibrated",
            "cell_count": "not measurable (no cell-boundary stain)", "calibrated_ECD":
            f"{m['calibrated_nuclear_density_per_mm2']:.0f} (nuclear-count surrogate)" if "calibrated_nuclear_density_per_mm2" in m
            else "not calibrated", "mean_cell_area": "not measurable (no cell boundaries)",
            "cell_area_CV": "not measurable (no cell boundaries); nuclear area CV in nuclear_abnormality_metrics",
            "hexagonality": "not measurable (no cell boundaries)",
            "cell_free_area_percentage": f"{100 * m['gap_fraction']:.1f} (nucleus-free gaps > 2x NN spacing)"
            if "gap_fraction" in m else "not measured",
            "nuclear_abnormality_metrics": json.dumps(nuc_abn), "junction_integrity": "not measurable (ZO-1/actin not in this export)",
            "grading_features_available": ", ".join(k for k in sr.INDICATORS if k in m) or "none",
            "provisional_grade": grade, "candidate_grade": candidate, "confidence": conf,
            "insufficient_evidence": str(insufficient), "damage_points": g["damage_points"] if g else "",
            "class_probabilities_rule_derived": json.dumps(g["class_probabilities"]) if g else "",
            "grading_rationale": " | ".join(rationale), "literature_basis": LIT, "rubric_version": sr.RUBRIC_VERSION,
            "Mam_review_status": "not reviewed",
        }
        out_rows.append(row)
        feats_json[iid] = {k: v for k, v in m.items() if not k.startswith("_")} | {"robust_z": g["robust_z"] if g else {}}
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out_rows)
    (VIS / "features.json").write_text(json.dumps({"rubric_version": sr.RUBRIC_VERSION, "reference_condition": REFERENCE_CONDITION,
                                                   "reference_n": full_ref.n, "reference_stats": full_ref.stats,
                                                   "images": feats_json}, indent=1, default=float), encoding="utf-8")
    sheets(out_rows)
    html_report(out_rows, full_ref)
    counts = {g: sum(1 for r in out_rows if r["provisional_grade"] == g) for g in (*sr.GRADES, sr.INSUFFICIENT)}
    print("provisional grades:", counts)
    for cond in sorted({r["source_condition"] for r in out_rows}):
        sub = [r["provisional_grade"] for r in out_rows if r["source_condition"] == cond]
        print(f"  {cond:18s}", {g: sub.count(g) for g in (*sr.GRADES, sr.INSUFFICIENT) if sub.count(g)})
    print(f"-> {OUT_CSV.relative_to(ROOT)}, {VIS.relative_to(ROOT)}/")
    return 0


def _font(size):
    for n in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


def sheets(rows):
    order = [*sr.GRADES, sr.INSUFFICIENT]
    f1, f2 = _font(18), _font(13)
    for g in order:
        sub = [r for r in rows if r["provisional_grade"] == g]
        old = VIS / f"grade_{g}.jpg"
        if not sub:
            if old.exists():
                old.unlink()
            continue
        cols, tile, lab = 4, 300, 92
        nr = (len(sub) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tile, 40 + nr * (tile + lab)), "white")
        d = ImageDraw.Draw(sheet)
        d.text((8, 10), f"Provisional grade: {g}  ({len(sub)} images) - research-derived, NOT ground truth; yellow = segmented nuclei",
               fill="black", font=f2)
        for k, r in enumerate(sub):
            x, y = (k % cols) * tile, 40 + (k // cols) * (tile + lab)
            p = VIS / "overlays" / f"{r['image_id']}.jpg"
            if p.exists():
                im = Image.open(p)
                im.thumbnail((tile - 8, tile - 8))
                sheet.paste(im, (x + 4, y))
            d.text((x + 6, y + tile - 6), f"{r['filename'][:30]}", fill="black", font=f1)
            d.text((x + 6, y + tile + 16), f"{r['source_condition']} | {r['magnification']} | n={r['nuclei_count']} | "
                   f"pts={r['damage_points']} | conf={r['confidence']}", fill=(60, 60, 60), font=f2)
            d.text((x + 6, y + tile + 34), f"sha {r['original_hash'][:12]}  cand={r['candidate_grade']}", fill=(90, 90, 90), font=f2)
            d.text((x + 6, y + tile + 52), r["grading_rationale"].split("|")[-1].strip()[:46], fill=(90, 90, 90), font=f2)
        sheet.save(old, quality=85)


def html_report(rows, ref):
    order = [*sr.GRADES, sr.INSUFFICIENT]
    counts = {g: sum(1 for r in rows if r["provisional_grade"] == g) for g in order}
    cards = []
    for g in order:
        sub = [r for r in rows if r["provisional_grade"] == g]
        if not sub:
            continue
        cards.append(f'<h2 id="{g}">{g} <span class="m">({len(sub)})</span></h2><div class="grid">')
        for r in sub:
            p = VIS / "overlays" / f"{r['image_id']}.jpg"
            img = ""
            if p.exists():
                im = Image.open(p)
                im.thumbnail((240, 240))
                b = io.BytesIO()
                im.save(b, "JPEG", quality=80)
                img = f'<img alt="{html.escape(r["filename"])}" src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}">'
            probs = json.loads(r["class_probabilities_rule_derived"]) if r["class_probabilities_rule_derived"] else {}
            bars = "".join(f'<div class="bar"><span>{k}</span><i style="width:{v * 100:.0f}%"></i><b>{v:.2f}</b></div>'
                           for k, v in probs.items())
            cards.append(
                f'<div class="card g-{g}">{img}<div class="meta"><div class="fn">{html.escape(r["filename"])}</div>'
                f'<div class="m">{html.escape(r["source_condition"])} · {r["magnification"]} · sha256 {r["original_hash"][:12]}…</div>'
                f'<div>Provisional: <b>{g}</b> (candidate {r["candidate_grade"] or "-"}, confidence {r["confidence"]})</div>'
                f'<div class="m">nuclei {r["nuclei_count"]} · density {html.escape(str(r["calibrated_nuclear_density"]))} · '
                f'gaps {html.escape(r["cell_free_area_percentage"].split(" ")[0])}% · points {r["damage_points"]}</div>'
                f'{bars}<div class="why">{html.escape(r["grading_rationale"])}</div></div></div>')
        cards.append("</div>")
    ref_rows = "".join(f"<tr><td>{k}</td><td>{m:.3f}</td><td>{s:.3f}</td></tr>" for k, (m, s) in ref.stats.items())
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Nucleus severity review</title><style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--m:#6b6b66;--card:#fff;--line:#e3e2dc;--bar:#3b6fb6;--w:#9a3412}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1b1b1a;--fg:#ececea;--m:#a5a5a0;--card:#262624;--line:#3a3a37;--bar:#7aa7e6;--w:#fdba74}}}}
body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,sans-serif;max-width:1400px}}
h1{{font-size:22px;margin:0 0 6px}} h2{{font-size:18px;margin:22px 0 8px}} .m{{color:var(--m);font-size:12px}}
.warn{{border:1px solid var(--w);color:var(--w);padding:8px 12px;border-radius:8px;max-width:950px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:10px}}
.card{{display:flex;gap:10px;background:var(--card);border:1px solid var(--line);padding:8px;border-radius:8px}}
img{{width:130px;height:130px;object-fit:cover;flex:none}} .meta{{min-width:0;flex:1;font-size:13px}}
.fn{{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}} .why{{color:var(--m);font-size:11px;margin-top:4px}}
.bar{{display:grid;grid-template-columns:70px 1fr 34px;gap:4px;align-items:center;font-size:11px;color:var(--m)}}
.bar i{{height:6px;background:var(--bar);display:block}} table{{border-collapse:collapse;font-size:12px}} td,th{{border:1px solid var(--line);padding:2px 8px}}
</style></head><body>
<h1>Nucleus provisional severity grading — review for the supervising expert</h1>
<div class="warn">Research-derived PROVISIONAL grades from automated DAPI nuclear measurements ({sr.RUBRIC_VERSION}).
They are NOT ground truth and NOT clinically validated. Cell boundaries, hexagonality and junction integrity cannot be measured
from these nuclear-only exports. Please grade independently in the annotation workbook before looking at the candidate grade.</div>
<p>Counts: {" · ".join(f'<a href="#{g}">{g}</a> {n}' for g, n in counts.items())}. Yellow outlines = segmented nuclei.
Bars = rule-derived grade likelihoods (a smoothed version of the point cut-offs, not calibrated probabilities).</p>
<details><summary>Reference distribution (untreated controls, n={ref.n}) and rule</summary>
<table><tr><th>indicator</th><th>median</th><th>robust SD</th></tr>{ref_rows}</table>
<p class="m">Each indicator: robust z vs reference; z&gt;2 → 1 point, z&gt;4 → 2 points. Points 0–1 CONTROL, 2–4 MILD, 5–7 MODERATE, ≥8 SEVERE
(project-specific cut-offs). Protocol: docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md.</p></details>
{"".join(cards)}</body></html>"""
    (VIS / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
