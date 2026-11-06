"""Generate the DATA visuals of the final evidence pack (charts, segmentation steps, failure cases, grading cards).

Every figure is drawn from real outputs: reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv,
reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json, datasets/Nucleus/manifests/nucleus_image_manifest.csv,
exports/nucleus_final_export/evaluation/model_comparison_all.csv (condition pilot only) and the original images.
Originals are read-only. Output: reports/FINAL_VISUALS/{charts,segmentation,grading}/ (PNG 200 dpi + SVG) and
captions appended to reports/FINAL_VISUALS/captions_data.json.

  python scripts/final_visuals_data.py
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cornea_ml.nucleus import severity_rules as sr  # noqa: E402

OUT = ROOT / "reports" / "FINAL_VISUALS"
GRADES_CSV = ROOT / "reports" / "NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv"
FEATS = ROOT / "reports" / "NUCLEUS_SEVERITY_VISUAL_REVIEW" / "features.json"
MANIFEST = ROOT / "datasets" / "Nucleus" / "manifests" / "nucleus_image_manifest.csv"
PILOT = ROOT / "exports" / "nucleus_final_export" / "evaluation" / "model_comparison_all.csv"

GRADE_ORDER = ["CONTROL", "MILD", "MODERATE", "SEVERE", "INSUFFICIENT_EVIDENCE"]
GRADE_COLOR = {"CONTROL": "#2e7d5b", "MILD": "#d9a21b", "MODERATE": "#d0661d", "SEVERE": "#b3261e",
               "INSUFFICIENT_EVIDENCE": "#8a8a85"}
COND_ORDER = ["Control", "Hypo", "Hypo+Met", "Met", "H1 (undocumented)"]
COND_COLOR = {"Control": "#2e7d5b", "Hypo": "#d9a21b", "Hypo+Met": "#7d5fb5", "Met": "#3a7cc0", "H1 (undocumented)": "#8a8a85"}
INDICATOR_LABEL = {"spacing_index": "Spacing index", "spacing_cv": "Spacing CV", "gap_fraction": "Gap fraction",
                   "area_cv": "Nuclear area CV", "irregular_fraction": "Irregular fraction",
                   "condensed_fraction": "Condensed fraction", "fragment_ratio": "Fragments / nucleus"}
CAPTIONS: list[dict] = []

plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "figure.dpi": 100})


def save(fig, sub: str, name: str, title: str, caption: str, kind: str, source: str, svg: bool = True) -> None:
    d = OUT / sub
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{name}.png", dpi=200)
    if svg:
        fig.savefig(d / f"{name}.svg")
    plt.close(fig)
    CAPTIONS.append({"file": f"{sub}/{name}.png", "svg": f"{sub}/{name}.svg" if svg else "", "title": title,
                     "caption": caption, "type": kind, "source": source})


def read_csv(p: Path) -> list[dict[str, str]]:
    with p.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def footer(fig, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8, color="#666")


# ------------------------------------------------------------------ charts
def charts(grades, feats, manifest):
    reps = [r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative"]
    src = "datasets/Nucleus/manifests/nucleus_image_manifest.csv"
    # 1 magnification
    mags = Counter(r["magnification"] or "unknown" for r in reps)
    order = [m for m in ["10X", "20X", "40X", "63X", "unknown"] if m in mags]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bars = ax.bar(order, [mags[m] for m in order], color="#3a7cc0")
    ax.bar_label(bars)
    ax.set_title("Unique Nucleus originals by magnification (n=81)")
    ax.set_ylabel("Unique images (SHA-256)")
    footer(fig, f"Source: {src} (primary, representative rows)")
    save(fig, "charts", "dataset_by_magnification", "Unique images by magnification",
         "81 unique originals after removing 8 byte-identical copies; 63X dominates, all untreated Controls are 40X.",
         "actual data", src)
    # 2 condition
    cond = Counter(r["condition"] for r in reps)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bars = ax.bar(COND_ORDER, [cond[c] for c in COND_ORDER], color=[COND_COLOR[c] for c in COND_ORDER])
    ax.bar_label(bars)
    ax.set_title("Unique originals by source experimental condition (context only, not severity)")
    ax.set_ylabel("Unique images")
    ax.tick_params(axis="x", labelsize=9)
    footer(fig, f"Source: {src}")
    save(fig, "charts", "dataset_by_condition", "Unique images by experimental condition",
         "Experimental condition from the documented folders. It is NOT a severity grade; H1's condition is undocumented.",
         "actual data", src)
    # 3 eligibility
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    gradable = Counter(g["source_condition"] for g in grades if g["insufficient_evidence"] == "False")
    insuff = Counter(g["source_condition"] for g in grades if g["insufficient_evidence"] == "True")
    x = np.arange(len(COND_ORDER))
    b1 = ax.bar(x, [gradable[c] for c in COND_ORDER], color="#2e7d5b", label="Gradable (>=15 nuclei, standard export)")
    b2 = ax.bar(x, [insuff[c] for c in COND_ORDER], bottom=[gradable[c] for c in COND_ORDER], color="#8a8a85",
                label="INSUFFICIENT_EVIDENCE (non-standard export)")
    ax.bar_label(b1, label_type="center", color="white")
    ax.set_xticks(x, COND_ORDER, fontsize=9)
    ax.set_title("Evidence eligibility per condition (77 gradable, 4 insufficient)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_ylabel("Unique images")
    footer(fig, "Source: reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
    save(fig, "charts", "dataset_eligibility", "Image quality and evidence eligibility",
         "All 81 images are 1024x1024 JPEG except 4 non-standard exports (PNG crops, a 2082x1410 export, a TIFF), "
         "which are INSUFFICIENT_EVIDENCE.", "actual data", "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
    # 4 grade distribution
    gc = Counter(g["provisional_grade"] for g in grades)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    labels = ["CONTROL", "MILD", "MODERATE", "SEVERE", "INSUFFICIENT\nEVIDENCE"]
    bars = ax.bar(labels, [gc.get(g, 0) for g in GRADE_ORDER], color=[GRADE_COLOR[g] for g in GRADE_ORDER])
    ax.bar_label(bars)
    ax.set_title("Provisional grade distribution (rule-derived, NOT expert-validated, n=81)")
    ax.set_ylabel("Images")
    footer(fig, "Source: reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv (rubric nucleus-provisional-rubric-1.0)")
    save(fig, "charts", "grade_distribution", "Provisional grade distribution",
         "72 CONTROL, 5 MILD (all confidence 0.42), 0 MODERATE, 0 SEVERE, 4 INSUFFICIENT_EVIDENCE. Not model performance.",
         "actual data", "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
    # 5 grade by condition / magnification
    for key, order_, name, title in (("source_condition", COND_ORDER, "grade_by_condition", "condition"),
                                     ("magnification", ["10X", "20X", "40X", "63X", "unknown"], "grade_by_magnification",
                                      "magnification")):
        fig, ax = plt.subplots(figsize=(8, 4))
        bottom = np.zeros(len(order_))
        for g in GRADE_ORDER:
            vals = np.array([sum(1 for r in grades if r[key] == o and r["provisional_grade"] == g) for o in order_])
            if vals.sum():
                b = ax.bar(order_, vals, bottom=bottom, color=GRADE_COLOR[g], label=g.replace("_", " "))
                ax.bar_label(b, labels=[str(v) if v else "" for v in vals], label_type="center", color="white", fontsize=9)
            bottom += vals
        ax.set_title(f"Provisional grade by {title}")
        ax.set_ylabel("Images")
        ax.legend(frameon=False, fontsize=9, bbox_to_anchor=(1.0, 1.0))
        ax.tick_params(axis="x", labelsize=9)
        footer(fig, "Source: reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
        save(fig, "charts", name, f"Provisional grade by {title}",
             f"Rule-derived grades split by {title}. No image receives MODERATE or SEVERE.", "actual data",
             "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
    # 6 confidence
    conf = Counter((g["provisional_grade"], g["confidence"]) for g in grades)
    levels = sorted({g["confidence"] for g in grades}, key=float)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bottom = np.zeros(len(levels))
    for g in GRADE_ORDER:
        vals = np.array([conf.get((g, l), 0) for l in levels])
        if vals.sum():
            b = ax.bar(levels, vals, bottom=bottom, color=GRADE_COLOR[g], label=g.replace("_", " "))
            ax.bar_label(b, labels=[str(v) if v else "" for v in vals], label_type="center", color="white", fontsize=9)
        bottom += vals
    ax.set_xlabel("Confidence (rule margin, capped; not a calibrated probability)")
    ax.set_ylabel("Images")
    ax.set_title("Confidence distribution")
    ax.legend(frameon=False, fontsize=9)
    footer(fig, "0.57 = 0 points; 0.42 = 1-2 points (0.5 from a boundary); 0.45 = cap for < 30 nuclei; 0.30 = cap when insufficient")
    save(fig, "charts", "confidence_distribution", "Confidence distribution",
         "Confidence = 0.35 + 0.15 x distance to the nearest grade boundary, capped (0.45 if < 30 nuclei, 0.30 if insufficient).",
         "actual data", "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
    # 7 feature distributions with reference band
    ref = feats["reference_stats"]
    by_id = {g["image_id"]: g for g in grades}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    rng = np.random.default_rng(0)
    for ax, (k, lab) in zip(axes.ravel(), INDICATOR_LABEL.items()):
        med, sd = ref[k]
        ax.axhspan(med - 2 * sd, med + 2 * sd, color="#2e7d5b", alpha=0.12, label="reference median ± 2 robust SD")
        ax.axhline(med, color="#2e7d5b", lw=1)
        ax.axhline(med + 2 * sd, color="#d9a21b", lw=1, ls="--", label="z = +2 (1 point)")
        ax.axhline(med + 4 * sd, color="#b3261e", lw=1, ls=":", label="z = +4 (2 points)")
        for i, c in enumerate(COND_ORDER):
            ys = [feats["images"][iid][k] for iid, g in by_id.items()
                  if g["source_condition"] == c and g["insufficient_evidence"] == "False" and k in feats["images"][iid]]
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(ys)), ys, s=14, color=COND_COLOR[c], alpha=0.85)
        ax.set_xticks(range(len(COND_ORDER)), ["Ctrl", "Hypo", "H+M", "Met", "H1"], fontsize=9)
        ax.set_title(lab, fontsize=11)
    axes.ravel()[-1].axis("off")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    axes.ravel()[-1].legend(h, l, loc="center", frameon=False)
    fig.suptitle("Measured nuclear indicators by condition vs the untreated-control reference (77 gradable images)",
                 fontweight="bold")
    footer(fig, "Source: reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json. Ctrl points are graded leave-one-out.")
    save(fig, "charts", "feature_distributions", "Feature distributions vs reference",
         "Each dot is one gradable image. Bands show the reference median ± 2 robust SD; dashed/dotted lines are the "
         "1- and 2-point thresholds.", "actual data", "reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json")
    # 8 reference vs sample: robust z heatmap of every gradable image
    rows = [g for g in grades if g["insufficient_evidence"] == "False"]
    rows.sort(key=lambda g: (GRADE_ORDER.index(g["provisional_grade"]), COND_ORDER.index(g["source_condition"])))
    Z = np.array([[feats["images"][g["image_id"]]["robust_z"].get(k, np.nan) for k in INDICATOR_LABEL] for g in rows])
    fig, ax = plt.subplots(figsize=(9, 13))
    im = ax.imshow(np.clip(Z, -4, 8), cmap="RdBu_r", vmin=-8, vmax=8, aspect="auto")
    ax.set_xticks(range(len(INDICATOR_LABEL)), list(INDICATOR_LABEL.values()), rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(rows)), [f"{g['filename'][:26]} [{g['provisional_grade'][:4]}]" for g in rows], fontsize=6)
    for (i, j), v in np.ndenumerate(Z):
        if np.isfinite(v) and v > 2:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=6, color="black")
    fig.colorbar(im, ax=ax, shrink=0.4, label="robust z vs reference (clipped to [-4, 8])")
    ax.set_title("Robust z of every gradable image (values > 2 printed = scoring indicators)")
    footer(fig, "Source: features.json robust_z")
    save(fig, "charts", "reference_vs_sample_zscores", "Reference vs sample: robust z per indicator",
         "Heatmap of robust z for all 77 gradable images; only cells with z > 2 contribute points.", "actual data",
         "reports/NUCLEUS_SEVERITY_VISUAL_REVIEW/features.json")
    # 9 calibrated density (H1)
    cal = [g for g in grades if g["calibrated_nuclear_density"] != "not calibrated"]
    cal.sort(key=lambda g: int(g["nuclei_count"]))
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = [int(g["nuclei_count"]) for g in cal]
    ys = [float(g["calibrated_nuclear_density"]) for g in cal]
    ax.scatter(xs, ys, color="#3a7cc0")
    for g, x_, y_ in zip(cal, xs, ys):
        ax.annotate(g["filename"].replace("Nuc_H1_", "").replace(".jpg", ""), (x_, y_), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    ax.axvline(80, color="#888", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("Nuclei counted in the field (log scale)")
    ax.set_ylabel("Calibrated nuclear density (/mm²)")
    ax.set_title("H1 series: calibrated nuclear density vs field sample size (17 images with CZI pixel size)")
    footer(fig, "Fields with >= 80 nuclei (right of dashed line) are the well-sampled ones. Small fields are inflated by "
                "edge effects. Reported for information only.")
    save(fig, "charts", "h1_calibrated_density", "Calibrated nuclear density (H1 only)",
         "Only the H1 series has physical pixel size (CZI metadata). Small fields overestimate density.", "actual data",
         "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv")
    # 10 condition-pilot comparison (appendix)
    pilot = read_csv(PILOT)
    best = {}
    for r in pilot:
        fam = "fine-tuned CNN" if r["family"] == "deep_learning" else "baseline" if r["family"] == "baseline" else "frozen features + classical"
        k = r["candidate"]
        if k not in best or float(r["outer_macro_f1_mean"]) > float(best[k]["outer_macro_f1_mean"]):
            best[k] = dict(r, fam=fam)
    rows_ = sorted(best.values(), key=lambda r: -float(r["outer_macro_f1_mean"]))
    show = rows_[:10] + [r for r in rows_[10:] if r["fam"] != "frozen features + classical"]
    show = sorted(show, key=lambda r: float(r["outer_macro_f1_mean"]))
    fam_c = {"frozen features + classical": "#3a7cc0", "fine-tuned CNN": "#d0661d", "baseline": "#8a8a85"}
    fig, ax = plt.subplots(figsize=(9, 6.5))
    y = np.arange(len(show))
    ax.barh(y, [float(r["outer_macro_f1_mean"]) for r in show], xerr=[float(r["outer_macro_f1_sd"]) for r in show],
            color=[fam_c[r["fam"]] for r in show], ecolor="#444", capsize=2)
    ax.set_yticks(y, [r["candidate"].replace("finetune:", "fine-tune ") for r in show], fontsize=8)
    ax.set_xlabel("Outer-fold macro-F1 (mean ± SD, 5 group folds x 3 seeds)")
    ax.set_title("APPENDIX - CONDITION PILOT (Control/Hypo/Hypo+Met/Met), NOT severity")
    for f_, c_ in fam_c.items():
        ax.bar(0, 0, color=c_, label=f_)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    footer(fig, "Source: exports/nucleus_final_export/evaluation/model_comparison_all.csv (SIT HPC run 2026-11-06). "
                "Selected: dinov2_small+handcrafted/logreg 0.676 (tie rule).")
    save(fig, "charts", "appendix_condition_pilot_comparison", "Condition-pilot model comparison (appendix)",
         "Best configuration per candidate plus all fine-tuned CNNs and baselines. These are experimental-condition "
         "results and say nothing about severity.", "actual data (condition pilot)", str(PILOT.relative_to(ROOT)))


# ------------------------------------------------------------------ segmentation figures
def _norm(a):
    hi = np.percentile(a, 99.5)
    return np.clip(a / hi if hi > 0 else a, 0, 1)


def _blue(a):
    a = _norm(a)
    return np.stack([a * 0.2, a * 0.4, a], -1)


def _label_rgb(labels):
    rng = np.random.default_rng(3)
    lut = rng.uniform(0.25, 1.0, (labels.max() + 1, 3))
    lut[0] = 0
    return lut[labels]


def seg_steps(manifest):
    from skimage.segmentation import find_boundaries
    by_fn = {r["filename"]: r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative"}
    picks = [("Nuc_c_40x_1.jpg", "Control/40x"), ("Nuc_MET7_63X_11.jpg", "MET/5 mM met 7 days/63x"),
             ("Nuc_H1_63X_1.jpg", "deekshaakka")]
    for fn, hint in picks:
        r = next(v for v in by_fn.values() if v["filename"] == fn and hint in v["relative_path"])
        plane = sr.dapi_plane(ROOT / "datasets" / r["relative_path"])
        dbg: dict = {}
        seg = sr.segment(plane, dbg)
        m = sr.measure(seg, None)
        from skimage.measure import regionprops
        props = [p for p in regionprops(seg.labels) if p.area >= 8]
        cents = np.array([p.centroid for p in props])
        fig, axes = plt.subplots(2, 3, figsize=(15, 10.4))
        ax = axes.ravel()
        ax[0].imshow(_blue(plane)); ax[0].set_title("1. Original DAPI (blue channel)", fontsize=11)
        ax[1].imshow(_norm(dbg["sqrt_flat"]), cmap="gray"); ax[1].set_title("2. Background-subtracted, sqrt intensity")
        ax[2].imshow(dbg["final_mask"], cmap="gray"); ax[2].set_title(f"3. Binary mask (Otsu, σ={dbg['sigma']:.1f}, closing r={dbg['closing_radius']})")
        ax[3].imshow(_label_rgb(seg.labels)); ax[3].plot(dbg["peaks"][:, 1], dbg["peaks"][:, 0], "w+", ms=5)
        ax[3].set_title(f"4. Watershed labels ({len(props)} nuclei; + = markers)")
        ov = _blue(plane).copy()
        ov[find_boundaries(seg.labels, mode="outer")] = (1, 0.85, 0.1)
        ax[4].imshow(ov); ax[4].set_title("5. Final segmentation overlay")
        ax[5].imshow(_blue(plane) * 0.6)
        if len(cents) > 1:
            d, idx = cKDTree(cents).query(cents, k=2)
            for (y0, x0), j in zip(cents, idx[:, 1]):
                ax[5].plot([x0, cents[j, 1]], [y0, cents[j, 0]], color="#ffd54f", lw=0.8)
            ax[5].scatter(cents[:, 1], cents[:, 0], s=6, color="white")
        ax[5].set_title("6. Measurements: centroids + nearest-neighbour links")
        for a in ax:
            a.axis("off")
        txt = (f"{fn}  |  {r['relative_path']}  |  sha256 {r['sha256'][:16]}…  |  typical nuclear diameter "
               f"{dbg['diameter_px']:.1f} px\nnuclei {m['nuclei_count']} · spacing index {m['spacing_index']:.3f} · spacing CV "
               f"{m['spacing_cv']:.3f} · gap fraction {m['gap_fraction']:.3f} · area CV {m['area_cv']:.3f} · irregular "
               f"{m['irregular_fraction']:.3f} · condensed {m['condensed_fraction']:.3f} · fragments/nucleus {m['fragment_ratio']:.3f}")
        fig.suptitle(txt, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
        name = "steps_" + fn.replace(".jpg", "")
        save(fig, "segmentation", name, f"Segmentation steps: {fn}",
             f"Real image {r['relative_path']} processed by severity_rules.segment(); every panel is an actual "
             "intermediate array.", "actual data", "src/cornea_ml/nucleus/severity_rules.py", svg=False)


def failure_cases(manifest):
    from skimage.segmentation import find_boundaries
    by_path = {r["relative_path"]: r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative"}
    cases = [
        ("Nucleus/Hypo+Met/Hypo +2.5mM MT 7 D/63x/Nuc_H7_MET7_63X_2.jpg", "Over-splitting: coarse chromatin nuclei cut in two",
         (0, 0, 640, 640), "overSplit"),
        ("Nucleus/deekshaakka/Nuc_H1_40X_2.jpg", "Merged / overlapping nuclei in a dense, blurry field", (0, 0, 640, 640), "merged"),
        ("Nucleus/deekshaakka/Nuc_H1_10X_1.jpg", "Low magnification + tissue edge: gap fraction inflated (graded MILD)",
         (0, 0, 1024, 1024), "lowMag"),
        ("Nucleus/MET/5 mM met 7 days/40x/Nuc_MET7_40X_1.jpg", "Out-of-focus region: dim nuclei missed", (0, 0, 1024, 1024), "dim"),
        ("Nucleus/Control/40x/Nuc_c_40x_2.jpg", "Successful: 40X control field", (0, 0, 1024, 1024), "good40x"),
        ("Nucleus/MET/5 mM met 7 days/63x/Nuc_MET7_63X_6.jpg", "Successful: 63X field", (0, 0, 1024, 1024), "good63x"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 11.2))
    for ax, (rel, title, (y0, x0, y1, x1), _) in zip(axes.ravel(), cases):
        r = by_path[rel]
        plane = sr.dapi_plane(ROOT / "datasets" / rel)
        seg = sr.segment(plane)
        ov = _blue(plane).copy()
        ov[find_boundaries(seg.labels, mode="outer")] = (1, 0.85, 0.1)
        ax.imshow(ov[y0:y1, x0:x1])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"{r['filename']} · sha {r['sha256'][:10]}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Segmentation quality: real successes and real failure modes (yellow = detected nucleus outline)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "segmentation", "segmentation_quality_examples", "Segmentation successes and failure modes",
         "Real images: over-splitting of coarse-chromatin nuclei, merged nuclei in dense blurry fields, low-magnification "
         "edge gaps, missed dim nuclei, and two successful fields.", "actual data",
         "src/cornea_ml/nucleus/severity_rules.py", svg=False)


def grading_cards(grades, feats, manifest):
    from skimage.segmentation import find_boundaries
    by_path = {r["relative_path"]: r for r in manifest if r["scope"] == "primary"}
    examples = [g for g in grades if g["filename"] == "Nuc_c_40x_1.jpg"][:1] + \
               [g for g in grades if g["filename"] == "Nuc_MET7_63X_11.jpg"][:1] + \
               [g for g in grades if g["provisional_grade"] == "INSUFFICIENT_EVIDENCE" and g["filename"].endswith(".png")][:1]
    for g in examples:
        r = by_path[g["relative_path"]]
        plane = sr.dapi_plane(ROOT / "datasets" / g["relative_path"])
        seg = sr.segment(plane)
        ov = _blue(plane).copy()
        ov[find_boundaries(seg.labels, mode="outer")] = (1, 0.85, 0.1)
        fig = plt.figure(figsize=(13, 5.6))
        a1 = fig.add_axes([0.0, 0.05, 0.42, 0.85])
        a1.imshow(ov); a1.axis("off")
        a1.set_title(f"{g['filename']} (yellow = segmented nuclei)", fontsize=10)
        grade = g["provisional_grade"]
        f = feats["images"].get(g["image_id"], {})
        z = f.get("robust_z", {})
        lines = [f"Provisional grade: {grade}   (candidate {g['candidate_grade'] or '-'})",
                 f"Confidence: {g['confidence']}   Damage points: {g['damage_points'] or '-'}",
                 f"Evidence status: {'INSUFFICIENT_EVIDENCE' if g['insufficient_evidence'] == 'True' else 'PROVISIONAL (not expert-validated)'}",
                 f"Source condition (context): {g['source_condition']}   Magnification: {g['magnification']}",
                 f"SHA-256: {g['original_hash'][:24]}…", ""]
        for k, lab in INDICATOR_LABEL.items():
            if k in f:
                flag = "  <- scores" if z.get(k, 0) > 2 else ""
                lines.append(f"{lab:<20} {f[k]:8.3f}   z {z.get(k, float('nan')):+6.2f}{flag}")
        lines.append(f"{'Nuclei segmented':<20} {g['nuclei_count']:>8}")
        lines += ["", "Rationale: " + g["grading_rationale"][:230]]
        a2 = fig.add_axes([0.45, 0.02, 0.55, 0.9]); a2.axis("off")
        a2.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=9.5, wrap=True)
        a2.add_patch(plt.Rectangle((0, 1.02), 0.35, 0.06, color=GRADE_COLOR[grade], transform=a2.transAxes, clip_on=False))
        a2.text(0.01, 1.035, grade.replace("_", " "), color="white", fontweight="bold", transform=a2.transAxes)
        if grade == "MILD":
            a2.text(0.38, 1.035, "LOW CONFIDENCE - candidate for expert review", color="#9a3412", fontweight="bold",
                    transform=a2.transAxes, fontsize=10)
        name = f"example_{grade.lower()}_{Path(g['filename']).stem.replace(' ', '_')}"
        save(fig, "grading", name, f"Actual {grade} example: {g['filename']}",
             f"Real image graded by the provisional rule; values from NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv and "
             f"features.json.", "actual data", "reports/NUCLEUS_PROVISIONAL_SEVERITY_GRADES.csv", svg=False)


def main() -> int:
    grades = read_csv(GRADES_CSV)
    feats = json.loads(FEATS.read_text(encoding="utf-8"))
    manifest = read_csv(MANIFEST)
    assert len(grades) == 81, len(grades)
    charts(grades, feats, manifest)
    seg_steps(manifest)
    failure_cases(manifest)
    grading_cards(grades, feats, manifest)
    (OUT / "captions_data.json").write_text(json.dumps(CAPTIONS, indent=1), encoding="utf-8")
    print(f"{len(CAPTIONS)} figures -> {OUT.relative_to(ROOT)}")
    for c in CAPTIONS:
        print("  ", c["file"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
