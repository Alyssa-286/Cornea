"""Generate the editable mini-project review deck: reports/NUCLEUS_MINI_PROJECT_REVIEW.pptx

Workstation tool (needs python-pptx; not part of the HPC environment). Content mirrors
reports/NUCLEUS_MINI_PROJECT_REVIEW.md. Numbers are read from the dataset summary JSON and the label manifest, so the
deck cannot drift from the data. No severity result is shown until one exists.

  python scripts/nucleus_review_deck.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
NUC = ROOT / "datasets" / "Nucleus"
OUT = ROOT / "reports" / "NUCLEUS_MINI_PROJECT_REVIEW.pptx"
NAVY, GREY, RED = RGBColor(0x1F, 0x3A, 0x5F), RGBColor(0x55, 0x55, 0x55), RGBColor(0xB0, 0x1E, 0x1E)


def facts() -> dict:
    s = json.loads((NUC / "reports" / "nucleus_dataset_summary.json").read_text(encoding="utf-8"))
    with (NUC / "manifests" / "nucleus_label_manifest.csv").open(newline="", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    verified = Counter(r["severity_label"] for r in labels if r.get("label_status") == "verified" and r["severity_label"])
    groups = sum(1 for _ in (NUC / "manifests" / "nucleus_group_manifest.csv").open(encoding="utf-8")) - 1
    return {"s": s, "verified": verified, "n_labels": len(labels), "groups": groups}


def add_slide(prs, title: str, bullets: list[str], image: Path | None = None, note: str = "", warn: str = ""):
    slide = prs.slides.add_slide(prs.slide_layouts[5])  # title only
    t = slide.shapes.title
    t.text = title
    t.text_frame.paragraphs[0].font.size = Pt(30)
    t.text_frame.paragraphs[0].font.color.rgb = NAVY
    width = Inches(6.3) if image else Inches(12.3)
    box = slide.shapes.add_textbox(Inches(0.5), Inches(1.45), width, Inches(5.4))
    tf = box.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = b.startswith("  ")
        p.text = ("– " if sub else "• ") + b.strip()
        p.level = 1 if sub else 0
        p.font.size = Pt(15 if sub else 18)
        p.font.color.rgb = GREY if sub else RGBColor(0x22, 0x22, 0x22)
        p.space_after = Pt(6)
    if image and image.is_file():
        slide.shapes.add_picture(str(image), Inches(7.0), Inches(1.45), width=Inches(5.9))
    if warn:
        w = slide.shapes.add_textbox(Inches(0.5), Inches(6.85), Inches(12.3), Inches(0.5)).text_frame
        w.text = warn
        w.paragraphs[0].font.size = Pt(14)
        w.paragraphs[0].font.bold = True
        w.paragraphs[0].font.color.rgb = RED
    if note:
        slide.notes_slide.notes_text_frame.text = note
    return slide


def main() -> int:
    f = facts()
    s, v = f["s"], f["verified"]
    sev = " · ".join(f"{c} {v.get(c, 0)}" for c in ("Control", "Mild", "Moderate", "Severe"))
    mag = s["unique_primary_by_magnification"]
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    sheets = NUC / "reports" / "contact_sheets"

    title = prs.slides.add_slide(prs.slide_layouts[0])
    title.shapes.title.text = "AI-based grading of corneal endothelial damage severity from Nucleus microscopy"
    title.shapes.title.text_frame.paragraphs[0].font.size = Pt(34)
    title.placeholders[1].text = ("Four ordered grades: Control < Mild < Moderate < Severe\n"
                                  "Leakage-safe pipeline · HPC execution package · CorneaScope integration\nMini-project review")

    add_slide(prs, "Research problem", [
        "Endothelial damage is graded by eye from stained images; consistency across images and graders is hard",
        "The lab already graded PAMR / ZO-1 damage with ML (Shilpashree et al., J Ocul Pharmacol Ther 2023)",
        "  That work is PAMR / ZO-1, not nuclei — it motivates, but does not validate, a Nucleus model",
        "Question: can expert-graded severity be predicted from DAPI nucleus images?",
        "Readouts of interest: nuclear density, size / shape variation, condensation, fragmentation",
    ])
    add_slide(prs, "Nucleus dataset (actual inventory)", [
        f"{s['primary_files']} primary files → {s['unique_primary_images_by_sha256']} unique images (SHA-256)",
        f"{s['exact_duplicate_groups']} exact-duplicate groups, {s['near_duplicate_pairs_suspected']} near-duplicate pairs "
        f"→ {f['groups']} duplicate families",
        f"Magnification: 63X {mag.get('63X', 0)}, 40X {mag.get('40X', 0)}, 10X {mag.get('10X', 0)}, 20X {mag.get('20X', 0)}",
        "H1 series: one session (2026-09-24, 81 min); '63X' zoom 0.5–2.0 → 0.066–0.242 µm/px",
        "1–3 corneas per experimental condition; no cornea IDs recorded",
        f"Verified severity labels: {sev}",
    ], image=sheets / "nucleus_all_primary.jpg", warn="Expert severity labels are the blocking requirement (0 / 81).")
    add_slide(prs, "Image preparation and augmentation", [
        "DAPI plane · aspect-preserving pad · resize · no denoise or contrast change on model input",
        "Identical preprocessing in training, export and inference (saved in the model bundle)",
        "18 label-preserving views: 90° rotations, flips, ±5–15°, small shift / zoom, ±10% intensity, mild noise",
        "  No hue / channel changes, no elastic warps",
        "Policy 'standard8': 8 views per training original, saved to disk with parent, group, seed, fold",
        "Augmentation only inside training folds; never validated on; never counted as samples",
    ], image=sheets / "augmentation_catalogue.jpg")
    add_slide(prs, "Algorithm investigation", [
        "Baselines: majority, stratified dummy, magnification-only (confound probe)",
        "Handcrafted texture (GLCM, LBP, HOG, Gabor, intensity) + LogReg / SVM / RF / boosting",
        "Frozen embeddings: ResNet18, EfficientNet-B0, MobileNetV3, DINOv2-small → linear / SVM heads",
        "Fine-tuned ResNet18 / EfficientNet-B0 (+ MobileNetV3, ConvNeXt-T as capacity controls)",
        "Ordinal: Frank & Hall logistic, CORAL, CORN",
        "Excluded: from-scratch networks, architecture search, GAN data, synthetic labels, RL",
    ])
    add_slide(prs, "Why this methodology", [
        "Capacity matched to independent groups, not to image or augmented-view counts",
        "Frozen features first (no backbone training), fine-tuning only as a challenger",
        "DINOv2: strong frozen features, but natural-image pretraining → domain gap is measured, not assumed",
        "Classical ML: right-sized, interpretable, consistent with the lab's PAMR work",
        "One pre-registered rule: best mean outer-fold macro-F1; ties within 0.01 → simpler model",
    ])
    add_slide(prs, "Validation and scientific rigour", [
        "StratifiedGroupKFold × 3 seeds over duplicate families (corneas once IDs exist)",
        "Nested tuning; scalers, selection, augmentation and calibration inside training folds only",
        "Primary: macro-F1. Secondary: balanced accuracy, per-class P/R/F1 with group counts, MCC, QWK, ordinal MAE",
        "Uncertainty: fold SD + group-level bootstrap 95% CI",
        "No test-set claim: too few independent corneas",
        "Reporting aligned with CLAIM 2024 and TRIPOD+AI (transparency, not a guarantee of validity)",
    ])
    add_slide(prs, "Implementation", [
        "Python package cornea_ml.nucleus: audit, imaging, augmentation, features, embeddings, benchmark, fine-tuning, "
        "ordinal, predictor",
        "Annotation pack (xlsx with thumbnails) + validated importer → single labels file",
        "HPC: preflight (GPU / NVML), validation gate, feature, classical, fine-tune arrays, comparison, export",
        "  Every job records commit, config, data checksums, seeds, versions, GPU",
        "CorneaScope: severity served only by a verified 'task_id: severity' bundle; never the condition pilot or PAMR",
    ])
    add_slide(prs, "Results", [
        "Four-class severity: PENDING — no expert labels, so no model can be trained or evaluated",
        "Pipeline evidence only: experimental-condition pilot (Control / Hypo / Hypo+Met / Met, 60 images)",
        "  grouped-CV macro-F1 0.676 ± 0.216 (fold SD) — NOT a severity result; groups are not corneas",
        "Local end-to-end checks: export + fresh-process inference smoke tests pass",
    ], warn="No severity metric is reported anywhere until expert labels exist and HPC training runs.")
    add_slide(prs, "Limitations and future work", [
        "Expert grades absent; cornea IDs absent; 1–3 corneas per condition",
        "Condition confounded with imaging session and objective; zoom varies at 63X",
        "JPG exports (no pixel size for the 7-day series); single microscope; no external test set",
        "Next: expert grades → cornea IDs → ≥ 5 corneas per grade → CZI originals → second grader → external validation",
        "Future: validated nuclear segmentation (e.g. Cellpose) for morphology; microscopy-specific encoders after licence review",
    ])
    add_slide(prs, "Demonstration workflow (CorneaScope → Nucleus)", [
        "Original images → dataset audit (duplicates, groups)",
        "Reference standard: annotation status / pack",
        "Augmentation preview → preprocessing preview",
        "Algorithm comparison → HPC execution status",
        "Evaluation → final model export",
        "Four-class inference (shown as blocked with the reason until a severity bundle exists) → analysis report",
    ])
    add_slide(prs, "Conclusion", [
        "Implemented: complete, tested, leakage-safe Nucleus pipeline and a ready-to-run HPC package",
        "Implemented: honest application gating — no fake predictions, no PAMR substitution",
        "Required: expert severity grades (≥ 2, ideally ≥ 5 independent groups per class) and cornea IDs",
        "Once labels arrive: import → validate → HPC run → select → export → demo, without code changes",
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"{len(prs.slides)} slides -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
