# Demo guide: CorneaScope with the Nucleus four-class severity AI (Phase 3)

## Before the demo (5 minutes)

1. Start the app from the project root `E:\cornea`:

   ```powershell
   .\.venv_app\Scripts\python.exe -m uvicorn corneascope_server.main:create_app --factory --app-dir webapp\backend --host 127.0.0.1 --port 8000
   ```

2. Open http://127.0.0.1:8000 and sign in with the operator account from `webapp/backend/.env`.
3. For the eye-bank pages (Eye bank menu, top right), load the demo dataset (**Eye bank → Settings & audit → Load demo
   dataset**, admin account) if the Command centre shows no units.
4. Open **Analyze images** and click the **Real** sample chip once. That loads the model (~8 s), so the live demo is
   fast. After that each image takes ~3 s on the laptop CPU (all 25 samples ≈ 1.5 min).
5. Projector: keep **Enhance micrographs** (top right of Analyze / Dataset / Research lab) switched **on**. It is a
   display-only brightness/contrast boost for the dark DAPI images; the model always sees the raw pixels. Click any
   micrograph to enlarge it (Esc closes it).

## Full-project tour (10–12 minutes)

| # | Page | What to say |
|---|---|---|
| 1 | **Home** | What the AI does in one line, the headline scores, and the **damage explorer** slider (drag Control → Severe to show the signs the model learned). Good for non-specialists. |
| 2 | **Analyze images** | The main demo (below): drag-and-drop upload or one-click samples, grades with confidence and evidence. |
| 3 | **Accuracy** | Scores with confidence intervals, per-grade rings, confusion heatmap, 23-model comparison chart, how it was trained, honest limits. |
| 4 | **Dataset** | Gallery, quality audit (SHA-256 duplicates, leakage groups), augmentation, preprocessing. |
| 5 | **Research lab** | Rule-based grader (transparent baseline, macro-F1 0.26), expert annotation, pipeline readiness, the earlier condition pilot (not severity), reports & files. |
| 6 | Eye bank menu | Command centre, storage monitoring, inventory, alerts, reports, settings & audit log. |

## Analyze + Accuracy: what to show (5 minutes)

1. **Accuracy page.** Grouped-CV macro-F1 **0.988 ± 0.008** (95% CI 0.979–0.995), QWK 0.995, accuracy 98.8%, and
   **77/77 untouched real micrographs called Control**.
2. **Per-class F1 + confusion matrix.** The few errors are between neighbouring grades (Mild↔Moderate), never
   Control↔Severe.
3. **Model comparison table.** 23 candidates on the same grouped folds (4 marked † are post-hoc follow-ups): rule-based grader (0.26) → handcrafted
   morphometrics (0.81–0.84) → frozen DINOv2 foundation models (0.96–0.97) → fine-tuned networks (up to 0.99).
4. **Analyze → "Try a sample: All" → "✓ 25 / 25 correct on samples".** These 5 micrographs were excluded from the exported model's
   training. Each card shows the grade, the probabilities, the ground truth with ✓/✗, the nucleus outlines (yellow)
   and the measured features (coverage, gaps, pleomorphism, condensed and fragmented nuclei) behind the grade.
5. **Real sample chip.** Untouched real micrographs → Control. This agrees with the rule-based rubric: the current DAPI
   images show no measurable damage.
6. **Upload any image**: drag it onto the drop zone (or click it, or paste with Ctrl+V).

## Key numbers (all in the report)

| Result | Value |
|---|---|
| Selected model (pre-registered rule) | ConvNeXt-Tiny + CORN ordinal head: macro-F1 0.988 [0.979–0.995], ROC-AUC 1.000, ECE 0.009 (well calibrated) |
| Selected vs best frozen foundation model (DINOv2-L + morphometrics, 0.968) | ΔF1 +0.020 [+0.008, +0.033], p = 0.002 (significant) |
| Best post-hoc follow-up (ViT-S DINOv2, LR 2e-5, 3 repeats) | 0.992; vs selected ΔF1 −0.004 [−0.013, +0.006], p = 0.35 (not significant, so the pre-registered model stays) |
| Larger backbone (ConvNeXt-Small) | 0.987, no gain |
| Domain shift (40X↔63X, untreated↔treated) | DINOv2-S keeps 0.84–0.92 macro-F1 |
| Diffusion harmonisation (GenAI) | Did not improve realism: discriminator AUC 0.92 → 0.98 (strength 0.25) and 0.99 (strength 0.10) |

## How to describe the method (accurate wording)

* "There are no real Mild, Moderate or Severe examples and no expert grades. So we built a **controlled synthetic
  benchmark**: every real micrograph is re-rendered at four damage grades with a literature-based damage model
  (clustered endothelial cell loss, compensatory enlargement, pleomorphism, pyknosis, karyorrhexis, irregular nuclei,
  DAPI fading). Controls go through the same pipeline with zero damage, so compositing artefacts can't give the
  grade away."
* "Evaluation is **grouped by real micrograph**: the model is always tested on micrographs it never saw. We report
  bootstrap confidence intervals, calibration and paired significance tests, and we test across magnification and
  treatment groups."
* "We chose the model with a **rule fixed before seeing the results**. Later recipe tweaks scored marginally higher,
  but not significantly, and we don't select on post-hoc results."
* "We also tested **generative-AI harmonisation**: a diffusion model (DDPM) trained from scratch on our real
  micrographs re-renders every synthetic image (SDEdit). We measured realism instead of assuming it. The DDPM made
  synthetic images *easier* to tell from real ones (discriminator AUC 0.92 → 0.98; still 0.99 at a lighter edit),
  and models scored lower on them. So we report it as a negative finding: it needs much longer training or a
  pretrained latent-diffusion model." Do **not** say the diffusion model made the images more realistic.
* "Scores measure recovery of the synthetic damage grade. **Agreement with expert grading of real damaged tissue
  is the next step**: blind expert grading → Cohen's κ, using the annotation tab."

Do **not** say the model was validated on real damaged corneas, or that it is clinically validated.

## Files

| What | Where |
|---|---|
| Report (all numbers, figures, limitations) | `reports/NUCLEUS_SEV3/NUCLEUS_FOUR_CLASS_SEVERITY_REPORT.md` |
| Exported model + manifest + checksums | `exports/nucleus_severity_ai/` |
| Demo images (held-out) | `datasets/Nucleus/synthetic_demo/` |
| Synthesis code | `src/cornea_ml/nucleus/synth.py`, `scripts/nucleus_synth_dataset.py` |
| Benchmark / fine-tuning / diffusion / realism / domain shift / extra metrics | `scripts/nucleus_sev3_*.py` |
| HPC job scripts | `reports/NUCLEUS_SEV3/hpc_jobs/` |
| HPC working copy | `sit-hpc:~/cornea-work/sev3` |
