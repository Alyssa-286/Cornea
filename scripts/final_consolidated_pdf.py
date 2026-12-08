"""Merge every reports/FINAL_*.md (+ the FINAL_VISUALS index) into one printable PDF:
reports/FINAL_CORNEASCOPE_CONSOLIDATED_REPORT.pdf

Markdown -> HTML (python-markdown + pymdown arithmatex), equations rendered by KaTeX, images embedded from
reports/FINAL_VISUALS, printed to A4 by headless Chromium (Playwright) with page numbers.
  python scripts/final_consolidated_pdf.py        (system Python with markdown, pymdown-extensions, playwright)
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
OUT = R / "FINAL_CORNEASCOPE_CONSOLIDATED_REPORT.pdf"
HTML_OUT = R / "FINAL_VISUALS" / "consolidated_report.html"
DOCS = [  # (file, part title)
    ("FINAL_CORNEASCOPE_COMPLETE_TECHNICAL_REPORT.md", "Complete technical report"),
    ("FINAL_CORNEASCOPE_IMPLEMENTATION_AUDIT.md", "Implementation audit"),
    ("FINAL_RESEARCH_BACKGROUND_AND_LITERATURE.md", "Research background and literature"),
    ("FINAL_NUCLEUS_DATASET_PROFILE.md", "Nucleus dataset profile"),
    ("FINAL_SEVERITY_ALGORITHM_EXPLANATION.md", "Severity grading algorithm"),
    ("FINAL_FEATURE_ENGINEERING_ANALYSIS.md", "Feature engineering"),
    ("FINAL_ALGORITHM_AND_MODEL_COMPARISON.md", "Algorithm and model comparison"),
    ("FINAL_RESULTS_AND_PERFORMANCE_ANALYSIS.md", "Results"),
    ("FINAL_WEBSITE_IMPLEMENTATION_AND_VERIFICATION.md", "Website implementation and verification"),
    ("FINAL_LIMITATIONS_AND_FAILURE_ANALYSIS.md", "Limitations and failure analysis"),
    ("FINAL_COMPLETED_AND_PENDING_WORK.md", "Completed and pending work"),
    ("FINAL_VISUALS/README.md", "Appendix — visual evidence index"),
]
ANCHOR = {Path(f).name: f"part-{i + 1}" for i, (f, _) in enumerate(DOCS)}
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"


def convert(md_path: Path, part: int) -> str:
    src = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists", "pymdownx.arithmatex"],
                             extension_configs={"pymdownx.arithmatex": {"generic": True}})
    base = md_path.parent

    def fix_src(m):
        p = (base / html.unescape(m.group(1))).resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return f'src="{p.as_uri()}"'
    body = re.sub(r'src="([^"]+)"', fix_src, body)

    def fix_href(m):
        h = html.unescape(m.group(1))
        if h.startswith(("http", "#", "mailto")):
            return m.group(0)
        name = Path(h.split("#")[0]).name
        if name in ANCHOR:
            return f'href="#{ANCHOR[name]}"'
        p = (base / h).resolve()
        return f'href="{p.as_uri()}"' if p.exists() else m.group(0)
    body = re.sub(r'href="([^"]+)"', fix_href, body)
    # prefix heading ids per part so anchors stay unique
    body = re.sub(r"<h1>", f'<h1 class="doc-title"><span class="part">Part {part}</span><br>', body, count=1)
    return body


parts, toc = [], []
for i, (f, title) in enumerate(DOCS, 1):
    p = R / f
    parts.append(f'<section class="doc" id="part-{i}">{convert(p, i)}<p class="src">Source file: reports/{f}</p></section>')
    toc.append(f'<li><a href="#part-{i}"><span>Part {i}</span> {html.escape(title)}</a><span class="file">{f}</span></li>')

page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>CorneaScope consolidated report</title>
<link rel="stylesheet" href="{KATEX}/katex.min.css">
<script src="{KATEX}/katex.min.js"></script><script src="{KATEX}/contrib/auto-render.min.js"></script>
<style>
@page {{ size: A4; margin: 16mm 14mm 18mm 14mm; }}
body {{ font: 10pt/1.45 "Segoe UI", Calibri, Arial, sans-serif; color: #1b2a3a; }}
h1 {{ font: 700 20pt/1.2 Cambria, Georgia, serif; margin: 0 0 10pt; color: #0b1f33; }}
h1 .part {{ font: 600 10pt Calibri, Arial, sans-serif; color: #2f6fe4; letter-spacing: .08em; text-transform: uppercase; }}
h2 {{ font: 700 14pt/1.25 Cambria, Georgia, serif; margin: 16pt 0 6pt; color: #0b1f33; break-after: avoid; }}
h3 {{ font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid; }}
p, li {{ orphans: 3; widows: 3; }}
table {{ border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 8.3pt; }}
th, td {{ border: 1px solid #d5dce6; padding: 3pt 5pt; vertical-align: top; text-align: left; overflow-wrap: anywhere; }}
th {{ background: #eef3fb; }}
tr {{ break-inside: avoid; }}
img {{ max-width: 100%; max-height: 205mm; display: block; margin: 8pt auto 2pt; break-inside: avoid; }}
p:has(> img) {{ break-inside: avoid; }}
pre {{ background: #f4f6f9; padding: 6pt 8pt; font-size: 7.6pt; white-space: pre-wrap; overflow-wrap: anywhere; break-inside: avoid; }}
code {{ font-family: Consolas, "Courier New", monospace; font-size: .92em; }}
blockquote {{ margin: 8pt 0; padding: 6pt 10pt; background: #fbf5ea; border-radius: 4pt; }}
.doc {{ break-before: page; }}
.src {{ color: #8a96a6; font-size: 8pt; margin-top: 14pt; }}
.cover {{ height: 255mm; display: flex; flex-direction: column; justify-content: center; }}
.cover h1 {{ font-size: 34pt; }}
.cover .sub {{ font: 15pt/1.4 Cambria, Georgia, serif; color: #33475e; margin-bottom: 18pt; }}
.cover .warn {{ background: #fbf5ea; color: #7a4d0b; padding: 8pt 12pt; border-radius: 4pt; font-weight: 600; }}
.cover .meta {{ color: #5b6878; margin-top: 18pt; }}
.toc {{ break-before: page; }} .toc ol {{ list-style: none; padding: 0; }}
.toc li {{ display: flex; justify-content: space-between; border-bottom: 1px dotted #c5ccd6; padding: 5pt 0; font-size: 11pt; }}
.toc a {{ color: #1b2a3a; text-decoration: none; }} .toc a span {{ color: #2f6fe4; font-weight: 600; margin-right: 6pt; }}
.toc .file {{ color: #8a96a6; font-size: 8.5pt; }}
a {{ color: #2f6fe4; }}
.katex-display {{ margin: 6pt 0; font-size: .92em; max-width: 100%; }}
</style></head><body>
<div class="cover">
  <h1>CorneaScope</h1>
  <div class="sub">Nucleus-based corneal endothelial severity assessment<br>Consolidated technical documentation — all reports, figures and evidence</div>
  <div class="warn">Provisional research grading (CONTROL · MILD · MODERATE · SEVERE). Not expert-validated, not a clinical diagnosis.
  The Control/Hypo/Hypo+Met/Met condition pilot is not a severity model.</div>
  <div class="meta">Repository Alyssa-286/Cornea · branch feature/nucleus-severity-readiness · documentation commit 4b5572e (based on c355d48)<br>
  Prepared 6 November 2026 · {len(DOCS)} parts · figures from reports/FINAL_VISUALS/</div>
</div>
<div class="toc"><h1>Contents</h1><ol>{''.join(toc)}</ol>
<p class="src">Part 1 summarises the whole project; Parts 2–11 are the detailed reports it refers to; Part 12 indexes every figure with its caption and source.
Links between parts are clickable.</p></div>
{''.join(parts)}
<script>renderMathInElement(document.body, {{delimiters: [{{left: "\\\\[", right: "\\\\]", display: true}}, {{left: "\\\\(", right: "\\\\)", display: false}}], throwOnError: false}}); window.__mathDone = true;</script>
</body></html>"""
HTML_OUT.write_text(page, encoding="utf-8")

with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    pg.goto(HTML_OUT.as_uri(), wait_until="networkidle")
    pg.wait_for_function("window.__mathDone === true", timeout=60000)
    errs = pg.evaluate("document.querySelectorAll('.katex-error').length")
    broken = pg.evaluate("[...document.images].filter(i => !i.complete || i.naturalWidth === 0).map(i => i.src)")
    pg.pdf(path=str(OUT), format="A4", print_background=True, display_header_footer=True,
           header_template="<div></div>",
           footer_template='<div style="font-size:7pt;color:#8a96a6;width:100%;padding:0 14mm;display:flex;justify-content:space-between">'
                           '<span>CorneaScope — consolidated technical documentation (provisional, not expert-validated)</span>'
                           '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>',
           margin={"top": "16mm", "bottom": "18mm", "left": "14mm", "right": "14mm"})
    b.close()
print("katex errors:", errs, "| broken images:", broken)
print("wrote", OUT)
