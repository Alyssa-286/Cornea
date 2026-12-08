"""Build reports/FINAL_CORNEASCOPE_ONE_PAGE_SUMMARY.pdf (A4, printable) with matplotlib.

Numbers are read from reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv; images are real project figures.
  .venv_app\\Scripts\\python.exe scripts\\final_one_page_summary.py [--png preview.png]
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V = ROOT / "reports" / "FINAL_VISUALS"
OUT = ROOT / "reports" / "FINAL_CORNEASCOPE_ONE_PAGE_SUMMARY.pdf"
rows = list(csv.DictReader((ROOT / "reports" / "NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv").open(encoding="utf-8")))
G = Counter(r["provisional_grade"] for r in rows)
INK, MUTED, BLUE, AMBER, RED, GREEN, TINT = "#1B2A3A", "#5B6878", "#2F6FE4", "#9A6412", "#A33A2B", "#2E7D5B", "#EEF3FB"
plt.rcParams.update({"font.family": "Arial", "font.size": 8.5})

fig = plt.figure(figsize=(8.27, 11.69))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 8.27); ax.set_ylim(11.69, 0); ax.axis("off")


def t(x, y, s, size=9, color=INK, weight="normal", style="normal", w=None, va="top"):
    import textwrap
    if w:
        s = "\n".join(textwrap.fill(p, w) for p in s.split("\n"))
    ax.text(x, y, s, fontsize=size, color=color, weight=weight, style=style, va=va, ha="left", linespacing=1.35)


def card(x, y, w, h, fill=TINT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fill, ec="none"))


def img(path, x, y, w, h):
    a = mpimg.imread(str(path))
    ih, iw = a.shape[:2]
    sc = min(w / iw, h / ih); pw, ph = iw * sc, ih * sc
    fig.add_axes([(x + (w - pw) / 2) / 8.27, 1 - (y + (h - ph) / 2 + ph) / 11.69, pw / 8.27, ph / 11.69]).imshow(a)
    fig.axes[-1].axis("off")


t(0.55, 0.45, "CorneaScope — Nucleus severity assessment: one-page summary", 17, weight="bold")
t(0.55, 0.85, "Status 6 Nov 2026 · commit c355d48 · "
   "PROVISIONAL research grading, not expert-validated, not a diagnosis", 8.5, MUTED, style="italic")

card(0.55, 1.2, 3.5, 1.75)
t(0.7, 1.3, "Objective", 11, BLUE, "bold")
t(0.7, 1.58, "Grade corneal endothelial damage from microscopy images as CONTROL · MILD · MODERATE · SEVERE, "
   "with the measurements and reasons behind each grade, and without claiming more than the images support.", 8.5, w=52)
card(4.22, 1.2, 3.5, 1.75)
t(4.37, 1.3, "Implemented", 11, BLUE, "bold")
t(4.37, 1.58, "• DAPI nuclear segmentation (Otsu + watershed)\n• 7 scale-free nuclear indicators\n"
   "• Robust z vs untreated Controls → points → grade\n• CSV, overlays, review HTML for 81 images\n"
   "• API + CorneaScope “Severity (provisional)” tab\n• Expert annotation workbook + importer", 8.5)

t(0.55, 3.15, "Current architecture", 11, BLUE, "bold")
img(V / "architecture" / "current_system_architecture.png", 0.55, 3.4, 7.17, 3.0)

t(0.55, 6.55, "Key algorithm", 11, BLUE, "bold")
t(0.55, 6.82, "For each indicator k: robust z = (x − median) / max(1.4826·MAD, floor) against 11 untreated Controls "
   "(leave-one-out for Controls). z > 2 → 1 point, z > 4 → 2 points. Total 0–1 CONTROL · 2–4 MILD · 5–7 MODERATE · ≥ 8 SEVERE "
   "(project-specific cut-offs). INSUFFICIENT_EVIDENCE for non-standard exports, < 15 nuclei, or nuclei too small.", 8.5, w=108)

t(0.55, 7.55, "Actual provisional results (81 unique images)", 11, BLUE, "bold")
for i, (g, lab, c) in enumerate([("CONTROL", "CONTROL", GREEN), ("MILD", "MILD (all conf. 0.42)", AMBER),
                                 ("MODERATE", "MODERATE", "#7D5FB5"), ("SEVERE", "SEVERE", RED),
                                 ("INSUFFICIENT_EVIDENCE", "INSUFFICIENT", "#6B6B66")]):
    t(0.55 + i * 1.45, 7.82, str(G[g]), 22, c, "bold")
    t(0.55 + i * 1.45, 8.28, lab, 8.5, MUTED)
t(0.55, 8.55, "Grade distributions, not accuracy: no expert grade exists. Calibrated density (H1 only) 3,300–5,500 nuclei/mm² "
   "in well-sampled fields.", 8, MUTED, style="italic", w=118)

card(0.55, 8.95, 3.5, 1.65)
t(0.7, 9.05, "Strongest outcomes", 11, GREEN, "bold")
t(0.7, 9.33, "• Reproducible: re-run matches all 81 grades\n• Every grade traceable to numbers + overlay\n"
   "• Works end to end in the browser (real uploads)\n• Tests: 89 research + 90 backend passed;\n  frontend build clean", 8.5)
card(4.22, 8.95, 3.5, 1.65, fill="#FBF3EE")
t(4.37, 9.05, "Important limitations", 11, RED, "bold")
t(4.37, 9.33, "• DAPI only: no cell borders, no ZO-1 / PAMR\n• 0 expert labels; 0 MODERATE / SEVERE\n"
   "• Controls 40X vs treated mostly 63X\n• No cornea IDs; pixel size for 17/81 only\n"
   "• Condition pilot (F1 0.676) is NOT severity", 8.5)

t(0.55, 10.75, "Needs Mam's validation:", 10, AMBER, "bold")
t(2.3, 10.76, "independent grades for all 81 images; whether nuclear signs are an acceptable basis (or PAMR/ZO-1 needed); cornea IDs.",
  8.5, w=82)
t(0.55, 11.15, "Next milestone:", 10, BLUE, "bold")
t(1.8, 11.16, "import Mam's grades → rule-vs-expert agreement (QWK, confusion matrix) = first real severity evaluation.", 8.5, w=95)

fig.savefig(OUT)
if "--png" in sys.argv:
    fig.savefig(sys.argv[sys.argv.index("--png") + 1], dpi=110)
print("wrote", OUT)
