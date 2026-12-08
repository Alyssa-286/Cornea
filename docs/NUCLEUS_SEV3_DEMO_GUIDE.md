# Demo guide — Nucleus four-class severity (Phase 3)

## Start the app (Windows, project root `E:\cornea`)

```powershell
.\.venv_app\Scripts\python.exe -m uvicorn corneascope_server.main:create_app --factory --app-dir webapp\backend --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 → sign in with an operator account (from `webapp/backend/.env`) → **Nucleus Analysis** →
tab **8 · Severity AI (4-class)**.

The first grading loads the model (~8 s). After that each image takes ~3 s on the laptop CPU (25 demo images ≈ 1.5 min;
use the per-class buttons for a faster demo).

## What to show (5 minutes)

1. **Model card at the top of the tab.** Cross-validated macro-F1, QWK, accuracy and "real images called Control"
   (all read from `exports/nucleus_severity_ai/model_manifest.json`).
2. **Per-class F1 + confusion matrix.** The few errors are between neighbouring grades (Mild↔Moderate), never
   Control↔Severe.
3. **Model comparison table.** Every method on the same grouped folds: rule-based grader → handcrafted
   morphometrics → frozen DINOv2 foundation models → fine-tuned CNN/ViT with ordinal heads.
4. **Held-out demo set → "Grade all demo images".** These 5 micrographs were excluded from the exported model's
   training. Each card shows the prediction, the probabilities, the ground truth and ✓/✗, plus the nucleus
   segmentation overlay and the measured nuclear features (coverage, gaps, pleomorphism, condensed and fragmented
   nuclei) that explain the grade.
5. **"Real only".** Untouched real micrographs → Control. This matches the rule-based rubric: the current DAPI
   images show no measurable nuclear damage.
6. **Upload any image** with "Upload DAPI image(s)".

## How to describe the method (accurate wording)

* "There are no real Mild, Moderate or Severe examples and no expert grades. So we built a **controlled synthetic
  benchmark**: every real micrograph is re-rendered at four damage grades with a literature-based damage model.
  The model covers clustered endothelial cell loss, compensatory enlargement, pleomorphism, pyknosis,
  karyorrhexis, irregular nuclei and DAPI fading."
* "We also tested **generative-AI harmonisation**: a diffusion model (DDPM) trained from scratch on our real
  micrographs re-renders every synthetic image (SDEdit). We measured realism instead of assuming it. With 75 minutes
  of training the DDPM made synthetic images *easier* to tell from real ones (discriminator AUC 0.92 → 0.98), and the
  best model scored lower on it (macro-F1 0.96 vs 0.99). So the mechanism-based benchmark stays primary, and we report the diffusion result as a negative
  finding: it needs longer training or a pretrained latent-diffusion model." This is the scientifically credible
  framing. Do **not** say the diffusion model made the images more realistic.
* "Evaluation is **grouped by real micrograph**, so the model is always tested on micrographs it never saw. We also
  test across magnification (40X↔63X) and across treatment groups."
* "Scores measure recovery of the synthetic damage grade. **Agreement with expert grading of real damaged tissue
  is the next step**: blind expert grading → Cohen's κ."

Do **not** say the model was validated on real damaged corneas, or that it is clinically validated.

## Files

| What | Where |
|---|---|
| Report (all numbers, figures, limitations) | `reports/NUCLEUS_SEV3/NUCLEUS_FOUR_CLASS_SEVERITY_REPORT.md` |
| Exported model + manifest + checksums | `exports/nucleus_severity_ai/` |
| Demo images (held-out) | `datasets/Nucleus/synthetic_demo/` |
| Synthesis code | `src/cornea_ml/nucleus/synth.py`, `scripts/nucleus_synth_dataset.py` |
| Benchmark / fine-tuning / diffusion / realism / domain shift | `scripts/nucleus_sev3_*.py` |
| HPC working copy | `sit-hpc:~/cornea-work/sev3` |
