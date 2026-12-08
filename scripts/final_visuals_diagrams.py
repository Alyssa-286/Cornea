"""Architecture / algorithm / workflow / roadmap diagrams for the final evidence pack.

Writes reports/FINAL_VISUALS/{architecture,algorithm,roadmap}/<name>.{mmd,png,svg}. The .mmd files are Mermaid sources
(editable; render at https://mermaid.live or with mermaid-cli). PNG/SVG are rendered here with matplotlib because no
Mermaid/Graphviz renderer is installed. Styles: solid green = implemented and tested; amber dashed = implemented,
partially tested; grey dashed = FUTURE / not implemented.

  python scripts/final_visuals_diagrams.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "FINAL_VISUALS"
STYLE = {
    "done": dict(fc="#e3f1ea", ec="#2e7d5b", ls="-", tc="#14412d"),
    "partial": dict(fc="#fdf2d8", ec="#b8860b", ls="--", tc="#5c4205"),
    "future": dict(fc="#efefed", ec="#8a8a85", ls=(0, (4, 3)), tc="#4a4a47"),
    "data": dict(fc="#e6eef9", ec="#3a7cc0", ls="-", tc="#173a63"),
    "warn": dict(fc="#fbe6e4", ec="#b3261e", ls="-", tc="#5c120d"),
}
MERMAID_CLASS = {"done": "fill:#e3f1ea,stroke:#2e7d5b,stroke-width:2px", "partial": "fill:#fdf2d8,stroke:#b8860b,stroke-dasharray:5 3",
                 "future": "fill:#efefed,stroke:#8a8a85,stroke-dasharray:4 3", "data": "fill:#e6eef9,stroke:#3a7cc0",
                 "warn": "fill:#fbe6e4,stroke:#b3261e"}
CAPTIONS: list[dict] = []


class Diagram:
    def __init__(self, w: float, h: float, title: str, subtitle: str = ""):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.w, self.h = w, h
        self.nodes: dict[str, tuple[float, float, float, float]] = {}
        self.ax.text(0.3, h - 0.35, title, fontsize=17, fontweight="bold", va="top")
        if subtitle:
            self.ax.text(0.3, h - 0.85, subtitle, fontsize=10.5, va="top", color="#444")
        self.mm_nodes: list[str] = []
        self.mm_edges: list[str] = []
        self.mm_class: dict[str, list[str]] = {}

    def box(self, key, x, y, w, h, text, style="done", size=10, bold_first=True):
        s = STYLE[style]
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=s["fc"], ec=s["ec"],
                                         lw=1.6, ls=s["ls"]))
        lines = text.split("\n")
        if bold_first:
            self.ax.text(x + w / 2, y + h - 0.22, lines[0], ha="center", va="top", fontsize=size, fontweight="bold", color=s["tc"])
            if len(lines) > 1:
                self.ax.text(x + w / 2, y + h - 0.22 - size * 0.024, "\n".join(lines[1:]), ha="center", va="top",
                             fontsize=size - 1.5, color=s["tc"], linespacing=1.25)
        else:
            self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=s["tc"])
        self.nodes[key] = (x, y, w, h)
        label = text.replace('"', "'").replace("\n", "<br/>")
        self.mm_nodes.append(f'    {key}["{label}"]')
        self.mm_class.setdefault(style, []).append(key)

    def group(self, x, y, w, h, label, color="#bbb"):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.2", fc="none", ec=color, lw=1.2,
                                         ls=(0, (2, 2))))
        self.ax.text(x + 0.15, y + h - 0.12, label, fontsize=9.5, color="#555", va="top", style="italic")

    def _anchor(self, key, side):
        x, y, w, h = self.nodes[key]
        return {"r": (x + w, y + h / 2), "l": (x, y + h / 2), "t": (x + w / 2, y + h), "b": (x + w / 2, y)}[side]

    def arrow(self, a, b, sa="r", sb="l", label="", style="-", color="#333", rad=0.0):
        p, q = self._anchor(a, sa), self._anchor(b, sb)
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.3, color=color, ls=style,
                                          connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
        if label:
            self.ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, label, fontsize=8, ha="center", color="#333",
                         bbox=dict(fc="white", ec="none", pad=0.5))
        self.mm_edges.append(f"    {a} -->{'|' + label + '|' if label else ''} {b}" if style == "-" else
                             f"    {a} -.->{'|' + label + '|' if label else ''} {b}")

    def legend(self, x, y, items=("done", "partial", "future")):
        names = {"done": "Implemented and tested", "partial": "Implemented, partially tested", "future": "FUTURE - not implemented",
                 "data": "Data / artefact", "warn": "Blocked / warning"}
        for i, k in enumerate(items):
            s = STYLE[k]
            self.ax.add_patch(FancyBboxPatch((x + i * 3.3, y), 0.5, 0.3, boxstyle="round,pad=0.01", fc=s["fc"], ec=s["ec"], ls=s["ls"], lw=1.4))
            self.ax.text(x + i * 3.3 + 0.62, y + 0.15, names[k], fontsize=9, va="center")

    def save(self, sub, name, title, caption, kind, direction="LR"):
        d = OUT / sub
        d.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(d / f"{name}.png", dpi=200)
        self.fig.savefig(d / f"{name}.svg")
        plt.close(self.fig)
        mm = [f"%% {title}", f"%% Generated by scripts/final_visuals_diagrams.py - {kind}", f"flowchart {direction}"]
        mm += self.mm_nodes + self.mm_edges
        for k, v in MERMAID_CLASS.items():
            mm.append(f"    classDef {k} {v}")
        for k, keys in self.mm_class.items():
            mm.append(f"    class {','.join(keys)} {k}")
        (d / f"{name}.mmd").write_text("\n".join(mm) + "\n", encoding="utf-8")
        CAPTIONS.append({"file": f"{sub}/{name}.png", "svg": f"{sub}/{name}.svg", "mermaid": f"{sub}/{name}.mmd",
                         "title": title, "caption": caption, "type": kind, "source": "scripts/final_visuals_diagrams.py"})


def current_architecture():
    d = Diagram(24, 15, "CorneaScope - CURRENT implemented architecture (Nucleus provisional severity)",
                "What exists today. Validated four-class severity and expert-label training are FUTURE (grey dashed).")
    d.group(0.3, 8.3, 11.3, 5.6, "Research pipeline - src/cornea_ml/nucleus/severity_rules.py + scripts/nucleus_provisional_grading.py")
    d.box("img", 0.6, 12.0, 3.2, 1.3, "1. Original microscopy image\nJPG/PNG/TIF upload or dataset file", "data")
    d.box("val", 4.3, 12.0, 3.2, 1.3, "2. Validation + format handling\ntype, size, decodable, standard export")
    d.box("dapi", 8.0, 12.0, 3.2, 1.3, "3-4. Preprocess + DAPI extraction\nblue channel /255, bg subtraction σ=50, sqrt")
    d.box("seg", 8.0, 10.1, 3.2, 1.4, "5. Nuclear segmentation\nOtsu, closing, fill holes,\ndistance-transform watershed")
    d.box("qc", 4.3, 10.1, 3.2, 1.4, "6. Segmentation QC\n>= 15 nuclei, median area >= 40 px,\nfocus score, saturation")
    d.box("feat", 0.6, 10.1, 3.2, 1.4, "7. Feature extraction\n7 scale-free indicators +\ncalibrated density if pixel size")
    d.box("ref", 0.6, 8.6, 3.2, 1.1, "8. Reference statistics\nuntreated Controls, median + 1.4826·MAD", "partial")
    d.box("grade", 4.3, 8.6, 3.2, 1.1, "9. Provisional grading engine\nrobust z -> points -> grade", "partial")
    d.box("evid", 8.0, 8.6, 3.2, 1.1, "10. Evidence + confidence\nPROVISIONAL / INSUFFICIENT_EVIDENCE", "partial")
    d.arrow("img", "val"); d.arrow("val", "dapi"); d.arrow("dapi", "seg", "b", "t"); d.arrow("seg", "qc", "l", "r")
    d.arrow("qc", "feat", "l", "r"); d.arrow("feat", "ref", "b", "t"); d.arrow("ref", "grade"); d.arrow("grade", "evid")
    d.group(12.2, 8.3, 11.4, 5.6, "CorneaScope backend - FastAPI (webapp/backend/corneascope_server)")
    d.box("svc", 12.6, 11.9, 5.0, 1.5, "11. NucleusService.provisional_severity()\nloads severity_rules.py by file path (isolated\nmodule) + features.json reference; audit log")
    d.box("api", 18.2, 11.9, 5.0, 1.5, "12. POST /api/nucleus/severity/provisional\noperator role, multipart files,\noptional pixel_size_um")
    d.box("cond", 12.6, 10.1, 5.0, 1.3, "Condition pilot (separate)\n/api/nucleus/predict - Control/Hypo/Hypo+Met/Met\nNOT severity", "data")
    d.box("valapi", 12.6, 8.6, 5.0, 1.2, "Validated severity\nPOST /api/nucleus/severity/predict -> 409\n(no expert-validated model)", "warn")
    d.arrow("evid", "svc", "r", "l", rad=-0.15); d.arrow("svc", "api")
    d.group(12.2, 3.7, 11.4, 4.3, "Frontend - React + TypeScript + Vite (webapp/frontend)")
    d.box("page", 12.6, 6.3, 5.0, 1.3, "13. Nucleus Analysis page\n11 tabs: overview ... readiness")
    d.box("tab", 18.2, 6.3, 5.0, 1.3, "14. Tab 8 - Severity (provisional)\nupload, optional pixel size, Grade")
    d.box("viz", 15.4, 4.1, 5.0, 1.6, "15. Result visualisation\ngrade pill, evidence status, confidence,\nlikelihood bars, overlay, measurements,\nCSV/JSON export", "partial")
    d.arrow("api", "tab", "b", "t", label="JSON"); d.arrow("page", "tab"); d.arrow("tab", "viz", "b", "r")
    d.group(0.3, 0.4, 11.3, 7.5, "Expert review and future validated model")
    d.box("csv", 0.6, 6.3, 3.2, 1.3, "Batch outputs\nPROVISIONAL_SEVERITY_GRADES.csv,\nvisual review HTML, overlays", "data")
    d.box("wb", 4.3, 6.3, 3.2, 1.3, "16. Mam expert-review workbook\nxlsx: thumbnails, criteria,\ncandidates (open after grading)")
    d.box("imp", 8.0, 6.3, 3.2, 1.3, "Validated annotation importer\nscripts/nucleus_import_annotations.py\n(tested; 0 labels imported)", "partial")
    d.box("labels", 8.0, 3.9, 3.2, 1.4, "17a. Expert grades + cornea IDs\nCONTROL/MILD/MODERATE/SEVERE\nFUTURE (none yet)", "future")
    d.box("train", 4.3, 3.9, 3.2, 1.4, "17b. Group-aware training + model\ncomparison (HPC stages 01-09,\ntask: severity) FUTURE", "future")
    d.box("vmodel", 0.6, 3.9, 3.2, 1.4, "17c. Validated four-class model\nexport task_id=severity; would\nreplace the 409 route - FUTURE", "future")
    d.box("agree", 6.0, 1.0, 5.2, 1.3, "Rule vs expert agreement (QWK, confusion matrix)\nFUTURE - first real severity evaluation", "future")
    d.arrow("evid", "csv", "b", "t"); d.arrow("csv", "wb"); d.arrow("wb", "imp")
    d.arrow("imp", "labels", "b", "t", style="--"); d.arrow("labels", "train", "l", "r", style="--"); d.arrow("train", "vmodel", "l", "r", style="--")
    d.arrow("labels", "agree", "b", "t", style="--")
    d.legend(13.0, 1.2)
    d.save("architecture", "current_system_architecture", "Current system architecture",
           "Implemented modules (green) from image input to the browser result and Mam's workbook; amber = implemented but only "
           "partially tested; grey dashed = future expert-validated path.", "architecture diagram (current)")


def future_architecture():
    d = Diagram(20, 9.5, "FUTURE / NOT YET IMPLEMENTED - validated four-class severity architecture",
                "Target design once expert grades, cornea IDs and junction channels exist. Nothing below is deployed today.")
    items = [("mam", "Expert grades (Mam + 2nd grader)\nadjudicated, per cornea"), ("chan", "Same-field channels\nDAPI + ZO-1 + PAMR (CZI, pixel size)"),
             ("ds", "Leakage-safe dataset\nspecimen-level groups,\n>= 5 corneas per grade"), ("feat", "Features\nnuclear + junction + cell-border\n(cell area CV, hexagonality)"),
             ("cmp", "Model comparison (HPC)\nclassical, frozen DINOv2/CNN,\nfine-tuned, ordinal CORAL/CORN"),
             ("test", "Independent held-out corneas\nnever used in selection"), ("cal", "Calibration + uncertainty\nreliability, abstention"),
             ("exp", "Versioned export\ntask_id=severity, checksums,\nmodel card"), ("app", "CorneaScope validated\nseverity endpoint + UI\n(replaces 409)")]
    xs = [0.4, 0.4, 4.6, 4.6, 8.8, 8.8, 13.0, 13.0, 16.4]
    ys = [6.0, 3.6, 6.0, 3.6, 6.0, 3.6, 6.0, 3.6, 4.8]
    for (k, t), x, y in zip(items, xs, ys):
        d.box(k, x, y, 3.6 if k != "app" else 3.3, 1.6, t, "future")
    d.arrow("mam", "ds"); d.arrow("chan", "feat"); d.arrow("ds", "cmp"); d.arrow("feat", "cmp", "r", "l", rad=0.15)
    d.arrow("cmp", "test", "b", "t"); d.arrow("test", "cal", "r", "l", rad=0.15); d.arrow("cal", "exp", "b", "t"); d.arrow("exp", "app", "r", "l")
    d.box("now", 0.4, 0.8, 8.2, 1.6, "Exists today and reused: annotation workbook + importer, group-aware CV, HPC stages, export with\n"
                                     "fresh-process smoke test, gated severity endpoint, provisional grader as a baseline/QA tool", "done", size=9.5)
    d.legend(10.2, 1.2, ("done", "future"))
    d.save("architecture", "future_validated_architecture", "Future validated-model architecture (NOT implemented)",
           "Conceptual target design. Every grey dashed component is future work.", "conceptual future design")


def frontend_backend():
    d = Diagram(20, 6.6, "Frontend / backend communication (provisional severity)", "Actual request path; verified in a throwaway local instance (port 8001).")
    seq = [("u", "User selects image(s)\nfile input, tab 8", "done"), ("fe", "Frontend\napi.nucSeverityProvisional()\nFormData 'files' + ?pixel_size_um", "done"),
           ("be", "FastAPI route\nauth: operator role\n422 if no files / bad pixel size", "done"), ("svc", "NucleusService\nsize/type/decode checks,\ntemp file, assess() + grade()", "done"),
           ("rules", "severity_rules.py\nsegment, measure, grade,\noverlay JPEG (base64)", "done"), ("resp", "JSON response\nprediction, likelihoods,\nfeatures, rationale, overlay", "done"),
           ("ui", "Results panel\npills, bars, measurements,\nCSV/JSON download", "partial")]
    for i, (k, t, s) in enumerate(seq):
        d.box(k, 0.3 + i * 2.8, 2.6, 2.55, 2.1, t, s, size=9.5)
        if i:
            d.arrow(seq[i - 1][0], k)
    d.ax.text(0.3, 1.6, "Errors: NucleusError -> 4xx message shown in the ErrorBox; unreadable or too-small images -> INSUFFICIENT_EVIDENCE result "
                        "(not an error). Validated route /api/nucleus/severity/predict stays 409.", fontsize=9.5)
    d.legend(0.3, 0.5)
    d.save("architecture", "frontend_backend_communication", "Frontend/backend communication",
           "Browser workflow from file selection to the results panel, with the actual functions and checks.", "architecture diagram (current)")


def pipeline():
    d = Diagram(24, 7.5, "One Nucleus image through the provisional severity pipeline", "Functions in src/cornea_ml/nucleus/severity_rules.py unless noted.")
    steps = [("o", "Original image\nRGB 1024x1024 JPG", "data"), ("v", "Validation\nsuffix, size, decode,\nstandard export flag", "done"),
             ("d", "DAPI extraction\ndapi_plane(): blue/255", "done"), ("p", "Preprocessing\nbg = Gauss σ50; clip;\nsqrt", "done"),
             ("s", "Segmentation\nsegment(): Otsu,\nclosing, watershed", "done"), ("q", "Segmentation QC\nassess(): >= 15 nuclei,\narea >= 40 px", "done"),
             ("f", "Feature extraction\nmeasure(): 7 ratios\n(+ density if px size)", "done"), ("r", "Reference comparison\nrobust z vs Controls\n(leave-one-out)", "partial"),
             ("g", "Decision rules\ngrade(): points ->\nCONTROL..SEVERE", "partial"), ("e", "Evidence check\nINSUFFICIENT if QC\nfails; confidence", "partial"),
             ("out", "Output\ngrade, likelihoods,\nfeatures, overlay", "data")]
    for i, (k, t, s) in enumerate(steps):
        x = 0.3 + (i % 6) * 3.95
        y = 3.7 if i < 6 else 1.2
        d.box(k, x, y, 3.55, 1.9, t, s, size=10)
    for i in range(1, len(steps)):
        a, b = steps[i - 1][0], steps[i][0]
        if i == 6:
            d.arrow(a, b, "b", "t", rad=-0.2)
        else:
            d.arrow(a, b)
    d.legend(16.2, 0.4, ("done", "partial", "data"))
    d.save("algorithm", "image_processing_pipeline", "Complete image-processing pipeline",
           "Every step with its function. Amber steps are implemented and unit-tested but their cut-offs are not expert-validated.",
           "algorithm diagram", "LR")


def segmentation_workflow():
    d = Diagram(22, 7, "Nuclear segmentation workflow - severity_rules.segment()", "Exact operations and parameters from the code (D = estimated nuclear diameter in px).")
    st = [("a", "plane (0-1)\nDAPI blue channel"), ("b", "flat = max(plane - Gauss(plane, σ=50), 0)\nbackground removal"),
          ("c", "root = sqrt(flat)\ncompress bright chromatin"), ("d", "Coarse mask\nGauss σ=3 -> Otsu -> closing r=3\n-> fill holes -> opening r=1"),
          ("e", "Typical area A\narea-weighted median of components\n(>= 30 px), capped by π(1.2·r90)²"),
          ("f", "D = sqrt(4A/π)\nfinal mask: Gauss σ=max(1.5, D/12),\nOtsu, closing r=round(D/10)"),
          ("g", "Fragments counted (8-25% of A)\nsmall objects <= 25% A removed"),
          ("h", "Distance transform, Gauss σ=max(1, D/15)\npeaks: min distance 0.6·D, height >= 0.12·D"),
          ("i", "Marker watershed on -distance\n-> labelled nuclei")]
    for i, (k, t) in enumerate(st):
        x = 0.3 + (i % 5) * 4.35
        y = 3.6 if i < 5 else 1.0
        d.box(k, x, y, 4.0, 1.9, t, "done", size=9.5)
    for i in range(1, len(st)):
        d.arrow(st[i - 1][0], st[i][0], "b" if i == 5 else "r", "t" if i == 5 else "l", rad=-0.25 if i == 5 else 0)
    d.save("algorithm", "segmentation_workflow", "Nuclear segmentation workflow",
           "Two-pass, scale-adaptive segmentation. Pass 1 estimates nuclear size; pass 2 smooths and splits at that size.",
           "algorithm diagram")


def feature_workflow():
    d = Diagram(22, 6.8, "Feature extraction - severity_rules.measure()", "From labelled nuclei (area >= 8 px) to the seven scale-free indicators.")
    d.box("lab", 0.3, 2.6, 3.4, 1.8, "Labelled nuclei\nregionprops: area, centroid,\nsolidity, mean intensity", "data")
    feats = [("si", "spacing_index = median NN dist / D_eq\n(D_eq = sqrt(4·median area/π))"), ("sc", "spacing_cv = SD(NN) / median(NN)"),
             ("gf", "gap_fraction = share of grid points in\nconvex hull > 2·median NN from a nucleus"),
             ("ac", "area_cv = SD(area) / mean(area)\n(interior nuclei)"), ("ir", "irregular_fraction = share solidity < 0.85"),
             ("cd", "condensed_fraction = share with area < 0.5·median\nAND intensity > 1.5·median"),
             ("fr", "fragment_ratio = fragments / nuclei"), ("dens", "density = nuclei / field mm²\n(only with pixel size; info only)")]
    for i, (k, t) in enumerate(feats):
        x = 4.4 + (i % 4) * 4.4
        y = 3.9 if i < 4 else 1.4
        d.box(k, x, y, 4.1, 1.5, t, "done" if k != "dens" else "partial", size=9, bold_first=False)
        d.arrow("lab", k, "r", "l", rad=0.0)
    d.save("algorithm", "feature_extraction_workflow", "Feature extraction workflow",
           "Formulas exactly as implemented. Density is reported only when the pixel size is known (H1 series).", "algorithm diagram")


def grading_workflow():
    d = Diagram(22, 7.5, "Reference statistics and provisional grading - build_reference() and grade()", "Robust statistics; cut-offs are PROJECT-SPECIFIC (not published).")
    d.box("ctrl", 0.3, 4.4, 4.2, 1.9, "Reference pool\n11 untreated Control images\n(sufficient evidence only)", "data")
    d.box("loo", 0.3, 1.6, 4.2, 1.9, "Leave-one-out\na Control image is graded against\nthe other 10", "done")
    d.box("stats", 5.2, 4.4, 4.4, 1.9, "Per indicator k\nm_k = median, s_k = max(1.4826·MAD,\n0.1·|m_k|, floor_k)", "done")
    d.box("z", 10.3, 4.4, 4.0, 1.9, "z_k = (x_k - m_k) / s_k\n(all indicators: larger = worse)", "done")
    d.box("pts", 15.0, 4.4, 3.4, 1.9, "points_k\n2 if z>4, 1 if z>2, else 0", "done")
    d.box("sum", 15.0, 1.6, 3.4, 1.9, "P = Σ points_k (max 14)\n0-1 CONTROL · 2-4 MILD\n5-7 MODERATE · >=8 SEVERE", "partial")
    d.box("conf", 10.3, 1.6, 4.0, 1.9, "confidence = min(0.9, 0.35 + 0.15·margin)\nmargin = min |P - {1.5, 4.5, 7.5}|\ncaps: 0.45 (<30 nuclei), 0.30", "partial")
    d.box("lik", 5.2, 1.6, 4.4, 1.9, "Likelihoods (display)\nsoftmax(-(P-c)²/(2·1.5²)),\nc = 0, 3, 6, 9.5 - NOT calibrated", "partial")
    d.box("floor", 18.9, 4.4, 2.8, 1.9, "floors\ngap 0.01\ncondensed 0.02\nfragments 0.02", "data", size=9)
    d.arrow("ctrl", "stats"); d.arrow("ctrl", "loo", "b", "t"); d.arrow("stats", "z"); d.arrow("z", "pts")
    d.arrow("pts", "sum", "b", "t"); d.arrow("sum", "conf", "l", "r"); d.arrow("conf", "lik", "l", "r")
    d.save("algorithm", "reference_and_grading_workflow", "Reference statistics and provisional grading",
           "Equations exactly as implemented in severity_rules.build_reference() and grade().", "algorithm diagram")


def decision_flow():
    d = Diagram(20, 8.5, "Severity decision and evidence-status flowchart", "How one image ends up with a grade or INSUFFICIENT_EVIDENCE.")
    d.box("in", 0.3, 6.0, 3.2, 1.3, "Image measured\nassess()", "data")
    d.box("q1", 4.2, 6.0, 3.6, 1.3, "Standard export?\n(1024 px JPEG, expected format)", "done")
    d.box("q2", 8.5, 6.0, 3.6, 1.3, ">= 15 nuclei and\nmedian area >= 40 px?", "done")
    d.box("ins", 4.2, 3.3, 7.9, 1.4, "INSUFFICIENT_EVIDENCE\ncandidate grade still computed when possible; confidence capped at 0.30", "warn")
    d.box("pts", 12.8, 6.0, 3.0, 1.3, "Compute points P\n(7 indicators)", "done")
    for i, (k, t, s) in enumerate([("c", "CONTROL\nP <= 1", "done"), ("m", "MILD\n2 <= P <= 4", "partial"),
                                    ("mo", "MODERATE\n5 <= P <= 7", "partial"), ("se", "SEVERE\nP >= 8", "partial")]):
        d.box(k, 12.8 + (i % 2) * 3.4, 3.4 - (i // 2) * 1.9, 3.1, 1.4, t, s)
    d.box("cap", 0.3, 1.0, 8.6, 1.3, "< 30 nuclei -> confidence capped at 0.45 (noisy ratios)\nAll outputs: evidence_status PROVISIONAL - expert review required", "partial", size=9.5)
    d.arrow("in", "q1"); d.arrow("q1", "q2", label="yes"); d.arrow("q2", "pts", label="yes")
    d.arrow("q1", "ins", "b", "t", label="no"); d.arrow("q2", "ins", "b", "t", label="no")
    for k in ("c", "m"):
        d.arrow("pts", k, "b", "t")
    d.arrow("pts", "mo", "r", "t", rad=-0.3); d.arrow("pts", "se", "r", "t", rad=-0.4)
    d.save("algorithm", "severity_decision_flowchart", "Severity decision and evidence-status flowchart",
           "Decision path for one image. On the current dataset only CONTROL, MILD and INSUFFICIENT_EVIDENCE occur.", "algorithm diagram")


def browser_workflow():
    d = Diagram(22, 4.6, "Browser workflow (as implemented)", "")
    st = ["User selects image", "Frontend upload\n(FormData)", "API request\nPOST .../provisional", "Backend validation\nrole, files, pixel size",
          "Nucleus grading service", "Feature extraction\nsegment + measure", "Rule-based grade", "API response JSON", "Results panel"]
    for i, t in enumerate(st):
        d.box(f"s{i}", 0.2 + i * 2.42, 1.4, 2.2, 1.8, t, "done" if i < 8 else "partial", size=9)
        if i:
            d.arrow(f"s{i - 1}", f"s{i}")
    d.save("architecture", "browser_workflow", "Browser workflow",
           "User-facing sequence for tab 8. The results panel was verified in a throwaway instance (see website report).", "architecture diagram (current)")


def roadmap():
    d = Diagram(24, 7.2, "Development roadmap - from provisional grading to a validated four-class model", "Phase 1 exists; phases 2-7 are future.")
    ph = [("p1", "Phase 1 - NOW\nProvisional system\ngrader, API, UI, workbook", "done"), ("p2", "Phase 2\nMam's expert validation\ngrades, adjudication, IDs", "future"),
          ("p3", "Phase 3\nPAMR + ZO-1 channels\nsame fields, CZI metadata", "future"), ("p4", "Phase 4\nValidated 4-class dataset\nspecimen groups, all grades", "future"),
          ("p5", "Phase 5\nModel comparison (HPC)\nclassical/DL/ordinal, grouped CV", "future"), ("p6", "Phase 6\nIndependent evaluation\nheld-out corneas", "future"),
          ("p7", "Phase 7\nProduction CorneaScope\ncalibrated, versioned model", "future")]
    for i, (k, t, s) in enumerate(ph):
        d.box(k, 0.3 + i * 3.42, 3.0, 3.1, 2.2, t, s, size=10)
        if i:
            d.arrow(ph[i - 1][0], k, style="-" if i == 1 else "--")
    d.ax.text(0.3, 1.9, "Gate between phases: Phase 2 needs >= 2 (ideally >= 5) independent groups per grade to pass the import gate; Phase 6 needs "
                        "corneas never used in model selection.", fontsize=10)
    d.legend(0.3, 0.6, ("done", "future"))
    d.save("roadmap", "development_roadmap", "Development roadmap", "Seven phases; only Phase 1 is implemented.", "conceptual future design")


def main():
    for fn in (current_architecture, future_architecture, frontend_backend, pipeline, segmentation_workflow, feature_workflow,
               grading_workflow, decision_flow, browser_workflow, roadmap):
        fn()
    (OUT / "captions_diagrams.json").write_text(json.dumps(CAPTIONS, indent=1), encoding="utf-8")
    for c in CAPTIONS:
        print(c["file"])


if __name__ == "__main__":
    main()
