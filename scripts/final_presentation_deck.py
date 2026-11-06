"""Build reports/FINAL_CORNEASCOPE_RESEARCH_PRESENTATION.pptx (editable; this script is its source).

All numbers are read from reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv, features.json and the condition-pilot
comparison CSV, or quoted from verified reports. Every picture is a real project figure or genuine screenshot from
reports/FINAL_VISUALS/. `--preview DIR` also renders approximate PNG previews (PIL, Calibri/Cambria metrics) for QA.

  .venv_app\\Scripts\\python.exe scripts\\final_presentation_deck.py [--preview DIR]
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "reports" / "FINAL_VISUALS"
OUT = ROOT / "reports" / "FINAL_CORNEASCOPE_RESEARCH_PRESENTATION.pptx"
W, H = 13.333, 7.5
HEAD, BODY = "Cambria", "Calibri"
INK, MUTED, BG_DARK = "1B2A3A", "5B6878", "0B1F33"
DAPI, GREEN, AMBER, RED, TINT, LINE = "2F6FE4", "2E7D5B", "B7791F", "A33A2B", "EEF3FB", "D5DCE6"

rows = list(csv.DictReader((ROOT / "reports" / "NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv").open(encoding="utf-8")))
G = Counter(r["provisional_grade"] for r in rows)
assert len(rows) == 81 and G["CONTROL"] == 72 and G["MILD"] == 5 and G["INSUFFICIENT_EVIDENCE"] == 4, G
assert all(r["confidence"] == "0.42" for r in rows if r["provisional_grade"] == "MILD")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
LOG: list[dict] = []  # for the preview renderer


def rgb(h):
    return RGBColor.from_string(h)


def slide(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(BG_DARK if dark else "FFFFFF")
    LOG.append({"dark": dark, "items": []})
    return s


def text(s, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, space=6, name=None):
    """runs: str, or list of paragraphs; each paragraph a str or list of (text, {opts})."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, 0)
    paras = runs if isinstance(runs, list) else [runs]
    log = []
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        segs = para if isinstance(para, list) else [(para, {})]
        lp = []
        for t, o in segs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
            lp.append((t, f.name, o.get("size", size), o.get("bold", bold), o.get("color", color)))
        log.append(lp)
    LOG[-1]["items"].append({"k": "text", "box": (x, y, w, h), "paras": log, "align": align, "space": space,
                             "anchor": anchor})
    return tb


def bullets(s, x, y, w, h, items, size=16, color=INK, space=8):
    paras = [[("•  ", {"color": DAPI, "bold": True})] + (it if isinstance(it, list) else [(it, {})]) for it in items]
    return text(s, x, y, w, h, paras, size=size, color=color, space=space)


def box(s, x, y, w, h, fill=TINT, line=None, rounded=True, name=None):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    LOG[-1]["items"].append({"k": "box", "box": (x, y, w, h), "fill": fill, "line": line})
    return shp


def pic(s, rel, x, y, w, h, align="center", name=None):
    """Fit image into the box preserving aspect ratio."""
    p = V / rel
    iw, ih = Image.open(p).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    px = x + (w - pw) / 2 if align == "center" else x
    py = y + (h - ph) / 2
    sh = s.shapes.add_picture(str(p), Inches(px), Inches(py), Inches(pw), Inches(ph))
    sh.name = name or Path(rel).stem
    LOG[-1]["items"].append({"k": "pic", "box": (px, py, pw, ph), "path": str(p)})
    return (px, py, pw, ph)


def title(s, t, sub=None, dark=False):
    text(s, 0.6, 0.38, W - 1.2, 0.75, t, size=32, bold=True, font=HEAD, color="FFFFFF" if dark else INK, name="Title")
    if sub:
        text(s, 0.6, 1.12, W - 1.2, 0.4, sub, size=15, color="B8C7DA" if dark else MUTED, italic=True, name="Subtitle")


def footer(s, n, src=None, dark=False):
    c = "8FA3BB" if dark else "8A96A6"
    text(s, 0.6, H - 0.42, 9.5, 0.3, src or "CorneaScope · Nucleus provisional severity · 2026-11-06", size=10, color=c)
    text(s, W - 1.6, H - 0.42, 1.0, 0.3, str(n), size=10, color=c, align=PP_ALIGN.RIGHT)


def stat(s, x, y, w, num, label, color=DAPI, numsize=44):
    text(s, x, y, w, 0.8, num, size=numsize, bold=True, color=color, font=HEAD)
    text(s, x, y + 0.85, w, 0.6, label, size=13, color=MUTED)


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


# 1 ------------------------------------------------------------------ title
s = slide(dark=True)
pic(s, "segmentation/steps_Nuc_MET7_63X_11.png", 7.4, 0.0, 5.9, 7.5)
box(s, 0, 0, 7.6, 7.5, fill=BG_DARK, rounded=False)
text(s, 0.7, 1.5, 6.6, 0.4, "PROJECT REVIEW · 6 NOVEMBER 2026", size=13, bold=True, color="8FB5FF")
text(s, 0.7, 2.0, 6.6, 1.9, "CorneaScope", size=54, bold=True, font=HEAD, color="FFFFFF")
text(s, 0.7, 3.05, 6.6, 1.4, "AI-assisted corneal endothelial damage assessment from DAPI nuclear images",
     size=22, color="DCE6F2", font=HEAD)
text(s, 0.7, 4.75, 6.4, 1.3, [
    "Four-level provisional severity: CONTROL · MILD · MODERATE · SEVERE",
    [("Provisional research grading — not expert-validated, not a diagnosis", {"color": "F0C36A", "bold": True})]],
     size=15, color="B8C7DA")
text(s, 0.7, 6.55, 6.4, 0.4, "Branch feature/nucleus-severity-readiness · commit c355d48", size=11, color="8FA3BB")
notes(s, "Image on the right: real segmentation steps for Nuc_MET7_63X_11.jpg (one of the five MILD candidates). "
         "Key framing for the whole talk: the grader works end to end, but its grades are provisional until Mam grades the images.")

# 2 ------------------------------------------------------------------ motivation
s = slide()
title(s, "Research motivation and problem",
      "Can a four-level damage grade be measured honestly from nuclear-stain images alone?")
bullets(s, 0.6, 1.8, 6.6, 4.6, [
    "Endothelial cells keep the cornea transparent and barely regenerate, so cell injury matters",
    "The lab stresses ex-vivo tissue (hypothermia, metformin) and wants an objective grade of the damage",
    "Target: CONTROL · MILD · MODERATE · SEVERE, with measurements and reasons for every grade",
    "Available Nucleus images: DAPI exports only (no cell borders, no ZO-1 / PAMR)",
    [("Constraint: ", {"bold": True}), ("no expert-graded image exists yet", {})],
], size=17)
box(s, 7.7, 1.8, 5.0, 4.6, fill=TINT)
stat(s, 8.1, 2.1, 2.2, "81", "unique original images")
stat(s, 10.4, 2.1, 2.2, "4", "target severity levels")
stat(s, 8.1, 3.9, 2.2, "0", "expert severity labels", color=RED)
stat(s, 10.4, 3.9, 2.2, "1", "channel (DAPI)", color=AMBER)
text(s, 8.1, 5.55, 4.4, 0.7, "Source: image manifest, annotation workbook (0/81 returned)", size=11, color=MUTED)
footer(s, 2)

# 3 ------------------------------------------------------------------ biology
s = slide()
title(s, "Corneal endothelium and injury indicators", "What damage looks like, and what a DAPI image can show")
hdr = [("Injury sign", 3.3), ("Measured by", 4.6), ("From DAPI?", 3.5)]
x0, y0 = 0.6, 1.8
cx = x0
for h_, w_ in hdr:
    text(s, cx, y0, w_, 0.4, h_, size=14, bold=True, color=MUTED)
    cx += w_ + 0.15
data = [("Cell loss", "cells / mm² (ECD)", "nuclear count; density only if calibrated (H1)", GREEN),
        ("Enlargement", "mean cell area", "proxy: nucleus spacing index", AMBER),
        ("Polymegathism", "cell-area CV", "proxy: spacing CV, nuclear area CV", AMBER),
        ("Pleomorphism", "% hexagonal cells", "not measurable (no borders)", RED),
        ("Junction damage", "ZO-1, PAMR (phalloidin)", "not measurable (channel absent)", RED),
        ("Apoptosis", "condensed / fragmented nuclei", "yes: condensed fraction, fragments", GREEN),
        ("Bare areas", "border stain, histology", "proxy: nucleus-free gap fraction", AMBER)]
for i, (a, b, c, col) in enumerate(data):
    y = y0 + 0.5 + i * 0.6
    box(s, x0, y - 0.05, 11.85, 0.52, fill="F6F8FB" if i % 2 == 0 else "FFFFFF", rounded=False)
    text(s, x0 + 0.1, y + 0.04, 3.2, 0.4, a, size=15, bold=True)
    text(s, x0 + 3.45, y + 0.04, 4.5, 0.4, b, size=15)
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x0 + 8.2), Inches(y + 0.12), Inches(0.2), Inches(0.2))
    dot.fill.solid(); dot.fill.fore_color.rgb = rgb(col); dot.line.fill.background()
    LOG[-1]["items"].append({"k": "box", "box": (x0 + 8.2, y + 0.12, 0.2, 0.2), "fill": col, "line": None})
    text(s, x0 + 8.55, y + 0.04, 3.3, 0.45, c, size=14)
text(s, 0.6, 6.5, 12, 0.4, "Green = measured directly · amber = nuclear proxy only · red = not measurable from these exports",
     size=12, color=MUTED)
footer(s, 3, "Sources: Joyce 2003; Cho 1999; Thanuja 2021; Li 2025 (see FINAL_RESEARCH_BACKGROUND_AND_LITERATURE.md)")
notes(s, "DAPI shows nuclei only. Most published mild-vs-moderate criteria use cell borders (area CV, hexagonality) or "
         "junctions, which these exports do not contain. That limits what any grader can do with this data.")

# 4 ------------------------------------------------------------------ literature
s = slide()
title(s, "Literature: what is published and what is ours", "Verified via PubMed / PMC / Crossref; cut-offs we propose are labelled project-specific")
cards = [("Kinoshita 2014 (JCS)", "ECD bands ≥2000 / 1000–2000 / 500–1000 / <500 cells/mm²", "Used: information only (human, calibrated H1 only)"),
         ("Li 2025, npj Digit Med", "CEE-System grades I–V: density + Xin-Value", "Needs cell borders: not computable"),
         ("Ninotta 2026, Sci Rep", "Hoechst nuclear count as an ECD surrogate", "Basis for nuclear density"),
         ("Cho 1999, IOVS", "Condensation and fragmentation in endothelial apoptosis", "Basis for two indicators"),
         ("Thanuja 2021, JOPT (same lab)", "Hypothermia damages PAMR and ZO-1", "Damage is junctional: invisible in DAPI"),
         ("Shilpashree 2023, JOPT", "Control/Mild/Moderate/Severe for PAMR & ZO-1", "The lab's four-grade scheme")]
for i, (a, b, c) in enumerate(cards):
    cx, cy = 0.6 + (i % 3) * 4.1, 1.8 + (i // 3) * 2.3
    box(s, cx, cy, 3.85, 2.05, fill=TINT)
    text(s, cx + 0.25, cy + 0.2, 3.4, 0.4, a, size=15, bold=True, color=DAPI)
    text(s, cx + 0.25, cy + 0.65, 3.4, 0.75, b, size=14)
    text(s, cx + 0.25, cy + 1.45, 3.4, 0.5, c, size=12, italic=True, color=MUTED)
text(s, 0.6, 6.5, 12, 0.4, [[("No publication gives nuclear-indicator thresholds for Mild / Moderate / Severe ", {"bold": True}),
                             ("→ our cut-offs are project-specific.", {})]], size=14)
footer(s, 4)

# 5 ------------------------------------------------------------------ dataset
s = slide()
title(s, "Nucleus dataset overview", "89 primary files → 81 unique originals (SHA-256); folder condition is context, not a grade")
pic(s, "charts/dataset_by_magnification.png", 0.6, 1.75, 5.3, 3.4)
pic(s, "charts/dataset_by_condition.png", 6.1, 1.75, 6.6, 3.4)
bullets(s, 0.6, 5.35, 12.1, 1.5, [
    "77 standard 1024 × 1024 JPEG exports + 4 non-standard (2 PNG crops, 1 large JPEG, 1 TIFF)",
    "Pixel size known only for H1 (17 images, CZI); 0 cornea IDs; 0 expert labels",
], size=15, space=4)
footer(s, 5, "Source: datasets/Nucleus/manifests/nucleus_image_manifest.csv")

# 6 ------------------------------------------------------------------ imaging limits
s = slide()
title(s, "Imaging characteristics and limitations", "Two facts shape everything that follows")
box(s, 0.6, 1.8, 5.9, 3.5, fill=TINT)
text(s, 0.9, 2.0, 5.4, 0.5, "1 · DAPI-only exports", size=20, bold=True, color=DAPI, font=HEAD)
bullets(s, 0.9, 2.65, 5.3, 3.6, [
    "Measured over 77 exports: R, G 99th pct ≤ 26 vs blue 75–253",
    "No ZO-1, no phalloidin / PAMR, no cell borders",
    "Cell area, hexagonality, junction integrity: not measurable",
], size=15)
box(s, 6.8, 1.8, 5.9, 3.5, fill="FBF5EA")
text(s, 7.1, 2.0, 5.4, 0.5, "2 · Acquisition confound", size=20, bold=True, color=AMBER, font=HEAD)
bullets(s, 7.1, 2.65, 5.3, 3.6, [
    "All 11 untreated Controls: 40X, one acquisition group",
    "Treated 7-day images: 36 of 53 at 63X, other sessions",
    "Treated groups look less irregular than Controls — most likely resolution / focus, not better health",
    "Magnification alone predicts condition above chance (pilot baseline 0.22 vs 0.16)",
], size=15)
text(s, 0.6, 5.65, 12.1, 0.9, [[("Consequence: ", {"bold": True}), ("every grade comes from nuclear indicators only, compared against a 40X reference — read differences between conditions with caution.", {})]], size=16)
footer(s, 6, "Sources: FINAL_NUCLEUS_DATASET_PROFILE.md; condition-pilot comparison")

# 7 ------------------------------------------------------------------ architecture
s = slide()
title(s, "Current system architecture", "Green = implemented and tested · amber = implemented, partially tested · grey dashed = FUTURE")
pic(s, "architecture/current_system_architecture.png", 0.6, 1.6, 12.1, 5.4)
footer(s, 7, "Source: reports/FINAL_VISUALS/architecture/current_system_architecture.mmd (+ .svg)")
notes(s, "Left: research pipeline in severity_rules.py and the batch script. Right: FastAPI backend and React frontend. "
         "Bottom left: Mam's workbook and the future validated path. Nothing in grey exists yet: no expert grades, no trained severity model. "
         "The validated severity endpoint returns 409.")

# 8 ------------------------------------------------------------------ preprocessing + segmentation
s = slide()
title(s, "Preprocessing and nuclear segmentation", "Two-pass, scale-adaptive: one code path for 40X and high-zoom 63X")
pic(s, "algorithm/segmentation_workflow.png", 0.6, 1.65, 12.1, 3.85)
cols = [("Preprocess", "Blue channel ÷ 255 · Gaussian background σ = 50 subtracted · √ intensity"),
        ("Scale (pass 1)", "Otsu mask → area-weighted typical nuclear area A, capped by distance-transform peaks → diameter d"),
        ("Split (pass 2)", "σ = d/12, closing r = d/10, Otsu · fragments 8–25 % of A · watershed on smoothed distance transform")]
for i, (a, b) in enumerate(cols):
    cx = 0.6 + i * 4.1
    box(s, cx, 5.65, 3.85, 1.35, fill=TINT)
    text(s, cx + 0.2, 5.75, 3.5, 0.35, a, size=14, bold=True, color=DAPI)
    text(s, cx + 0.2, 6.12, 3.5, 0.85, b, size=12)
footer(s, 8, "Code: src/cornea_ml/nucleus/severity_rules.py · segment()")
notes(s, "Libraries: SciPy ndimage (Gaussian, morphology, distance transform) and scikit-image (Otsu, peak_local_max, watershed). "
         "The typical nucleus size is estimated per image so the smoothing and closing scale with the nucleus. "
         "Without that, one setting over-merges at 40X or over-splits at high zoom.")

# 9 ------------------------------------------------------------------ segmentation examples
s = slide()
title(s, "Segmentation on a real image", "Nucleus/Control/40x/Nuc_c_40x_1.jpg — every panel is an actual intermediate array")
pic(s, "segmentation/steps_Nuc_c_40x_1.png", 0.6, 1.6, 7.6, 5.4)
pic(s, "segmentation/segmentation_quality_examples.png", 8.4, 1.6, 4.3, 3.0)
bullets(s, 8.4, 4.75, 4.3, 2.3, [
    "117 nuclei, d = 45.7 px",
    "Works at 40X and 63X",
    "Known errors: split kidney nuclei, merged pairs, missed dim nuclei (right half here), tissue edges",
], size=13, space=4)
footer(s, 9, "Source: scripts/final_visuals_data.py calling severity_rules.segment()")

# 10 ----------------------------------------------------------------- features
s = slide()
title(s, "Feature extraction: seven scale-free indicators", "Ratios of lengths or fractions, so magnification and zoom cancel out")
pic(s, "algorithm/feature_extraction_workflow.png", 0.6, 1.6, 12.1, 3.0)
feats = [("Spacing index", "median NN distance ÷ nuclear diameter"), ("Spacing CV", "SD ÷ median of NN distances"),
         ("Gap fraction", "hull area > 2 × median NN from any nucleus"), ("Nuclear area CV", "SD ÷ mean of nuclear area"),
         ("Irregular fraction", "solidity < 0.85"), ("Condensed fraction", "< 0.5 × median area and > 1.5 × median intensity"),
         ("Fragment ratio", "pieces 8–25 % of nuclear area ÷ nuclei")]
for i, (a, b) in enumerate(feats):
    cx, cy = 0.6 + (i % 4) * 3.05, 4.8 + (i // 4) * 1.05
    box(s, cx, cy, 2.9, 0.92, fill=TINT)
    text(s, cx + 0.15, cy + 0.08, 2.6, 0.3, a, size=13, bold=True, color=DAPI)
    text(s, cx + 0.15, cy + 0.4, 2.65, 0.5, b, size=11)
box(s, 0.6 + 3 * 3.05, 4.8 + 1.05, 2.9, 0.92, fill="FBF5EA")
text(s, 0.75 + 3 * 3.05, 4.88 + 1.05, 2.6, 0.8, "Density (nuclei/mm²): reported for H1 only, never graded", size=11, color=AMBER, bold=True)
footer(s, 10, "Code: severity_rules.measure()")
notes(s, "These are plausible proxies from the literature on cell loss, polymegathism, cell-free areas and apoptosis. "
         "None is validated as a severity marker. Nuclear density is not the same as endothelial cell density in every field: "
         "missed or split nuclei and small high-zoom fields bias it.")

# 11 ----------------------------------------------------------------- grading algorithm
s = slide()
title(s, "Provisional severity grading algorithm", "Robust comparison with untreated Controls → damage points → grade")
steps = [("1 · Reference", "11 untreated Controls (40X). Per indicator: median μ and s = max(1.4826·MAD, floor). Leave-one-out for Controls."),
         ("2 · Robust z", "z = (x − μ) / s, oriented so larger = more damage-like. Only z > 2 counts."),
         ("3 · Points", "z > 2 → 1 point, z > 4 → 2 points; sum over 7 indicators (0–14)."),
         ("4 · Grade", "0–1 CONTROL · 2–4 MILD · 5–7 MODERATE · ≥ 8 SEVERE (project-specific cut-offs)."),
         ("5 · Evidence", "INSUFFICIENT if non-standard export, < 15 nuclei or median area < 40 px. Confidence = 0.35 + 0.15 × distance to boundary.")]
pic(s, "algorithm/severity_decision_flowchart.png", 0.6, 1.55, 12.1, 2.95)
for i, (a, b) in enumerate(steps):
    cx = 0.6 + i * 2.45
    box(s, cx, 4.65, 2.3, 2.3, fill=TINT)
    text(s, cx + 0.15, 4.75, 2.0, 0.35, a, size=14, bold=True, color=DAPI)
    text(s, cx + 0.15, 5.15, 2.0, 1.75, b, size=12)
footer(s, 11, "Code: severity_rules.build_reference(), grade(); protocol docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md")
notes(s, "Worked example Nuc_MET7_63X_11.jpg: area CV 0.591 gives z = (0.591 − 0.414)/0.080 = +2.21 → 1 point; "
         "fragment ratio 0.304 gives z = (0.304 − 0.145)/0.059 = +2.71 → 1 point. Total 2 points → MILD. "
         "Confidence: distance to boundary 1.5 is 0.5 → 0.35 + 0.075 = 0.42. One indicator alone can reach at most MILD; "
         "MODERATE needs at least three abnormal indicators together, which protects against a single artefact. "
         "The floor on the spread stops near-zero indicators (gaps, condensed nuclei) from exploding the z-score.")

# 12 ----------------------------------------------------------------- comparison
s = slide()
title(s, "Algorithm comparison and rationale", "Severity and experimental condition are different tasks")
box(s, 0.6, 1.8, 6.0, 4.9, fill=TINT)
text(s, 0.9, 1.95, 5.5, 0.45, "Severity track", size=20, bold=True, color=DAPI, font=HEAD)
bullets(s, 0.9, 2.55, 5.5, 4.1, [
    [("Selected: ", {"bold": True}), ("reference-normalised rule (needs no labels, explainable, reproducible)", {})],
    [("Not run: ", {"bold": True}), ("classical ML, frozen deep features, CNNs, ordinal heads — code ready, 0 expert labels", {})],
    [("Rejected: ", {"bold": True}), ("training on the rule's own grades — circular; 0 MODERATE / SEVERE examples", {})],
    [("No accuracy exists ", {"bold": True, "color": RED}), ("for severity", {"color": RED})],
], size=14)
pic(s, "charts/appendix_condition_pilot_comparison.png", 6.9, 1.8, 5.8, 3.6)
text(s, 6.9, 5.5, 5.8, 1.2, [
    [("Condition pilot (NOT severity): ", {"bold": True}),
     ("DINOv2 + handcrafted, LogReg, grouped-CV macro-F1 0.676 ± 0.216 (linear SVM 0.683; simpler model chosen by tie rule). Fine-tuned CNNs 0.28–0.48.", {})]],
     size=12, color=INK)
footer(s, 12, "Source: exports/nucleus_final_export/evaluation/model_comparison_all.csv (54 candidates)")
notes(s, "Why not a CNN now: no ground truth, two of four classes empty, 81 images from few corneas without IDs, and confounded "
         "acquisition. Even on the easier condition task, fine-tuned CNNs scored 0.28–0.48 against 0.68 for frozen features. "
         "The condition pilot predicts treatment groups; a treated image is not automatically damaged.")

# 13 ----------------------------------------------------------------- results
s = slide()
title(s, "Provisional grading results (81 images)", "Grade distributions — not model performance; no expert truth exists")
for i, (n, lab, col) in enumerate([("72", "CONTROL", GREEN), ("5", "MILD · all confidence 0.42", AMBER),
                                   ("0", "MODERATE", "7D5FB5"), ("0", "SEVERE", RED), ("4", "INSUFFICIENT EVIDENCE", "6B6B66")]):
    stat(s, 0.6 + i * 2.45, 1.7, 2.3, n, lab, color=col, numsize=40)
pic(s, "charts/grade_by_condition.png", 0.6, 3.35, 7.2, 3.3)
bullets(s, 8.1, 3.5, 4.6, 3.2, [
    "Re-run today: identical on all 81",
    "MILD candidates have technical explanations (tissue edge, blur, split nuclei)",
    "H1 density 3,300–5,500 nuclei/mm² in well-sampled fields",
    "Treated groups look less disordered than Controls: acquisition, not treatment benefit",
], size=14, space=6)
footer(s, 13, "Source: reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
notes(s, "MILD: Nuc_H1_10X_1 (gap fraction at the tissue edge), Nuc_H1_40X_2 and _3 (area CV in dense blurry fields), "
         "Nuc_MET7_63X_3 and _11 (area CV / fragments with ~23 nuclei). INSUFFICIENT: the four non-standard exports. "
         "No image reached 5 points, so no MODERATE or SEVERE example exists; none was created.")

# 14 ----------------------------------------------------------------- website
s = slide()
title(s, "CorneaScope website and inference workflow", "Nucleus Analysis → 8 · Severity (provisional) · real uploads, throwaway instance")
pic(s, "screenshots/02_severity_tab_before_upload.png", 0.6, 1.65, 7.0, 4.4)
pic(s, "screenshots/04_mild_result_card.png", 7.85, 1.65, 2.3, 5.2)
pic(s, "screenshots/05_insufficient_result_card.png", 10.35, 1.65, 2.3, 5.2)
text(s, 0.6, 6.2, 7.0, 0.8, "FastAPI · POST /api/nucleus/severity/provisional → grade, evidence status, confidence, features, z, overlay. "
     "Validated /severity/predict returns 409.", size=12, color=MUTED)
footer(s, 14, "Screenshots: reports/FINAL_VISUALS/screenshots/ (port 8001, generated test account)")

# 15 ----------------------------------------------------------------- testing
s = slide()
title(s, "Verification and testing (run 2026-11-06)", "What each check proves — and what it does not")
tbl = [("Check", "Result", "Proves", "Does not prove"),
       ("Research pytest", "89 passed", "pipeline, importer, grader on synthetic nuclei", "segmentation accuracy on real nuclei"),
       ("Backend pytest", "90 passed", "API schema, roles, CSRF, 409 gate", "browser rendering"),
       ("Frontend", "typecheck + build clean", "types compile, bundle builds", "runtime behaviour"),
       ("Grader re-run", "81 / 81 identical", "deterministic, reproducible", "correctness of grades"),
       ("Browser upload", "CONTROL / MILD / INSUFF.", "file input → API → results card", "OS file dialog itself"),
       ("Export SHA-256", "matches stored hash", "condition bundle untouched", "—")]
cw = [2.4, 2.6, 3.7, 3.4]
for r_, row in enumerate(tbl):
    y = 1.8 + r_ * 0.68
    if r_:
        box(s, 0.6, y - 0.08, sum(cw) + 0.3, 0.62, fill="F6F8FB" if r_ % 2 else "FFFFFF", rounded=False)
    cx = 0.7
    for c_, cell in enumerate(row):
        text(s, cx, y, cw[c_] - 0.1, 0.55, cell, size=14 if r_ else 13, bold=(r_ == 0 or c_ == 1),
             color=MUTED if r_ == 0 else (GREEN if c_ == 1 else INK))
        cx += cw[c_]
footer(s, 15, "Logs: reports/FINAL_VISUALS/test_logs/")

# 16 ----------------------------------------------------------------- limitations
s = slide()
title(s, "Limitations and interpretation", "Worked example: the MILD candidate Nuc_MET7_63X_11.jpg")
pic(s, "grading/example_mild_Nuc_MET7_63X_11.png", 0.6, 1.65, 7.6, 3.4)
text(s, 0.6, 5.15, 7.6, 1.5, "2 points from nuclear area CV (z +2.21) and fragments (z +2.71). The overlay shows kidney-shaped "
     "nuclei split in two — the grade may be a segmentation artefact. That is why it is low confidence and goes to Mam.",
     size=13, color=INK)
bullets(s, 8.5, 1.7, 4.2, 5.0, [
    "DAPI only: no borders, no ZO-1 / PAMR",
    "0 expert labels; 0 MODERATE / SEVERE",
    "No cornea IDs → no specimen-level evaluation",
    "Controls 40X vs treated 63X",
    "Cut-offs project-specific; confidence heuristic",
    "Segmentation not measured against manual truth",
], size=14, space=6)
footer(s, 16)

# 17 ----------------------------------------------------------------- done vs pending
s = slide()
title(s, "Completed versus pending")
cols = [("Completed and demonstrated", GREEN, ["Dataset audit, DAPI-only verified", "Segmentation + 7 indicators",
                                               "Provisional grades for 81 images, reproducible", "API + Severity tab, real uploads",
                                               "Annotation workbook + importer", "Condition pilot on SIT HPC", "89 + 90 tests, clean build"]),
        ("Partial / needs verification", AMBER, ["Cut-offs not expert-validated", "Segmentation has no manual truth",
                                                 "API treats every upload as standard export", "No automated frontend tests",
                                                 "Density for H1 only", "Local deployment only"]),
        ("Pending", RED, ["Mam's independent grades (P0)", "Grading basis: nuclei or PAMR/ZO-1 (P0)", "Cornea IDs (P0)",
                          "Junction channels of the same fields", "Examples of all four grades", "Grouped model comparison + held-out test"])]
for i, (h_, col, items) in enumerate(cols):
    cx = 0.6 + i * 4.1
    box(s, cx, 1.5, 3.85, 4.6, fill=TINT)
    text(s, cx + 0.25, 1.65, 3.4, 0.45, h_, size=17, bold=True, color=col, font=HEAD)
    bullets(s, cx + 0.25, 2.25, 3.4, 4.45, items, size=13, space=5)
footer(s, 17, "Details: reports/FINAL_COMPLETED_AND_PENDING_WORK.md")

# 18 ----------------------------------------------------------------- conclusion
s = slide(dark=True)
title(s, "Future work and conclusion", dark=True)
pic(s, "roadmap/development_roadmap.png", 0.6, 1.3, 12.1, 3.65)
box(s, 0.6, 5.1, 12.1, 1.7, fill="15324F")
text(s, 0.9, 5.25, 11.5, 1.5, [
    [("Conclusion: ", {"bold": True, "color": "8FB5FF"}),
     ("a transparent, reproducible nuclear grading pipeline runs end to end in CorneaScope. On DAPI-only exports it finds almost no damage signal (72 CONTROL, 5 low-confidence MILD).", {})],
    [("Next action: ", {"bold": True, "color": "F0C36A"}),
     ("Mam grades the 81 images in the workbook, says whether nuclear signs are an acceptable basis, and we obtain cornea IDs and junction channels.", {})]],
     size=15, color="FFFFFF", space=8)
footer(s, 18, dark=True)
notes(s, "Roadmap: 1 current provisional system (done); 2 Mam's validation; 3 PAMR/ZO-1 channels; 4 leakage-safe four-class "
         "dataset; 5 grouped model comparison; 6 independent held-out corneas; 7 production with calibrated confidence.")

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")


# ------------------------------------------------------------------ QA preview renderer (approximate)
def preview(outdir: Path, dpi=110):
    from PIL import ImageDraw, ImageFont
    outdir.mkdir(parents=True, exist_ok=True)
    fonts = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf",
             ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf"}
    problems = []
    for n, sl in enumerate(LOG, 1):
        im = Image.new("RGB", (int(W * dpi), int(H * dpi)), "#" + (BG_DARK if sl["dark"] else "FFFFFF"))
        d = ImageDraw.Draw(im)
        for it in sl["items"]:
            x, y, w, h = [v * dpi for v in it["box"]]
            if it["k"] == "box":
                d.rounded_rectangle([x, y, x + w, y + h], radius=6, fill="#" + it["fill"],
                                    outline=("#" + it["line"]) if it["line"] else None)
            elif it["k"] == "pic":
                p = Image.open(it["path"]).convert("RGB").resize((max(1, int(w)), max(1, int(h))))
                im.paste(p, (int(x), int(y)))
            else:
                cy = y
                for para in it["paras"]:
                    words = []
                    for t, fn, sz, b, col in para:
                        f = ImageFont.truetype(fonts[(fn, bool(b))], int(sz * dpi / 72))
                        for wd in t.replace("  ", "  ").split(" "):
                            words.append((wd, f, col))
                    line, lw, lh = [], 0, 0
                    lines = []
                    for wd, f, col in words:
                        ww = d.textlength(wd + " ", font=f)
                        if lw + ww > w + 1 and line:
                            lines.append((line, lh)); line, lw = [], 0
                        line.append((wd, f, col, ww)); lw += ww
                        lh = max(lh, f.size * 1.2)
                    if line:
                        lines.append((line, lh))
                    for ln, lh_ in lines:
                        tot = sum(t[3] for t in ln)
                        cx = x + (w - tot) / 2 if it["align"] == PP_ALIGN.CENTER else x + (w - tot) if it["align"] == PP_ALIGN.RIGHT else x
                        for wd, f, col, ww in ln:
                            d.text((cx, cy), wd, font=f, fill="#" + col); cx += ww
                        cy += lh_
                    cy += it["space"] * dpi / 72
                if cy - it["space"] * dpi / 72 > y + h + 2:
                    problems.append(f"slide {n}: text overflows box at {it['box']} by {(cy - y - h) / dpi:.2f} in: "
                                    f"{it['paras'][0][0][0][:40]!r}")
                if x + w > W * dpi + 1 or y + h > H * dpi + 1:
                    problems.append(f"slide {n}: box off-slide {it['box']}")
        im.save(outdir / f"slide-{n:02d}.png")
    print("\n".join(problems) or "no overflow detected")


if "--preview" in sys.argv:
    preview(Path(sys.argv[sys.argv.index("--preview") + 1]))
