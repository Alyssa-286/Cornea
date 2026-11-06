# Limitations and failure analysis

## 1. Data limitations

| Limitation | Evidence | Effect | Mitigation now | What fixes it |
|---|---|---|---|---|
| **DAPI-only exports** | R/G p99 ≤ 26 vs B 75–253 over 77 exports | only nuclear features | grade only from nuclear indicators; say so everywhere | export ZO-1 / phalloidin channels |
| **No cell-border channel** | — | no cell area, polymegathism, hexagonality | reported "not measurable" in CSV/API | border stain of the same fields |
| **No ZO-1 / PAMR** | — | the lab's main damage readout (Thanuja 2021) is invisible | — | junction channels; PAMR dataset alignment |
| **No expert labels** | 0/81 | no accuracy; cut-offs untested | provisional status; review workbook | Mam's independent grades |
| **No MODERATE / SEVERE** | 72/5/0/0 | four-class model impossible | — | more damaged samples, other channels |
| **No specimen IDs** | 0/81 | cannot group by cornea; leakage risk | grouping by duplicate families | cornea IDs from the lab |
| **Acquisition confounding** | Controls 11/11 at 40X, one group; treated 36/53 at 63X | biological comparisons and ML confounded | scale-free indicators; magnification baseline; explicit caveats | Controls and treated imaged in the same session and objective |
| **Calibration for 17/81 only** | CZI only for H1 | density for H1 only | density never graded | CZI originals for all series |
| **Non-standard exports** | 4 files | cannot be compared | INSUFFICIENT_EVIDENCE | original standard exports |
| **H1 condition unknown** | folder "deekshaakka" | cannot be used as a group | context only | lab documentation |

## 2. Segmentation failure modes (seen in real overlays)

![Failure modes](FINAL_VISUALS/segmentation/segmentation_quality_examples.png)

| Failure | Where | Why | What was tried / changed | Residual |
|---|---|---|---|---|
| Over-splitting of coarse-chromatin / kidney nuclei | `Nuc_H7_MET7_63X_2`, `Nuc_MET7_63X_11` | textured chromatin gives several distance peaks | √ intensity, smoothing σ = d/12, closing r = d/10, min peak distance 0.6 d, peak threshold 0.12 d | some kidney nuclei still split → inflates area CV and fragment count (affects a MILD candidate) |
| Merged touching nuclei | dense blurry H1 40X (`Nuc_H1_40X_2`) | one distance peak for two nuclei; blur | scale-adaptive closing kept modest; no iterative size refinement (it merged more) | merged pairs raise area CV (two MILD candidates) |
| Dim nuclei missed | out-of-focus parts of 40X fields (`Nuc_MET7_40X_1`, right half of `Nuc_c_40x_1`) | single global Otsu threshold | √ compression and background subtraction | undercounts; inflates spacing and gaps locally |
| Tissue edge counted as gap | `Nuc_H1_10X_1` | gaps near the border | gaps measured only inside the convex hull of nuclei | concave tissue edges still count (MILD candidate) |
| Fixed-scale first attempt | early version | one σ for 40X and high-zoom 63X fails at one end | two-pass size estimate (area-weighted, capped by distance-transform peaks) | estimate can be biased in textured fields |

No manual nucleus annotation exists, so segmentation accuracy (e.g. F1 / IoU per nucleus) has **not** been measured;
only synthetic-lattice tests and visual review.

## 3. Method limitations
- Cut-offs (z > 2/4, points 2/5/8) are **project-specific**; no published basis.
- Reference = 11 Controls from one acquisition group; MAD from 11 values is itself noisy; three indicators use a floor.
- One-sided scoring: lower-than-reference values never score, so "less irregular than control" is invisible.
- Confidence and likelihoods are heuristics, not calibrated.
- Indicators are not biologically validated as severity markers.

## 4. Failed or abandoned approaches

| Approach | What happened | Lesson |
|---|---|---|
| Fine-tuned CNNs on the condition task | macro-F1 0.28–0.48 vs 0.68 frozen features | too little data to fine-tune; expected under the protocol |
| HPC preflight on `nvidia-smi` | job 3887 failed on NVML driver/library mismatch | gate on a CUDA matmul (`0f39aff`) |
| First HPC validation | job 3890 checksum failure (file edited after unzip) | checksums worked as designed; bundle rebuilt |
| Severity track on HPC | stage 01 with `task: severity` exits 2 | correct: no labels |
| Training on rule grades | rejected before running | circular; 0 examples in two classes |
| Using Shimazaki's 4-feature table | could not verify (scanned PDF) | not used |

## 5. Why a four-class CNN now would be scientifically unjustified
1. No ground truth: any "accuracy" would be against folder names (conditions) or the rule's own output.
2. Two of four classes have zero examples.
3. ~81 images from few corneas, no cornea IDs → no leakage-safe evaluation across specimens.
4. Confounded acquisition: a CNN would likely learn magnification/session.
5. The signal the lab cares about (junctions) is not in the input.

## 6. Why the deterministic grader is still useful
- It works without labels and explains every decision with numbers and an overlay.
- It is reproducible bit-for-bit (verified) and versioned (`rubric_version`).
- It turns 81 images into a short review list (5 MILD candidates, 4 insufficient) for Mam.
- After Mam grades, it becomes the baseline that any trained model must beat, and its agreement with her (QWK) is the
  first real severity evaluation.
- The API, UI, audit log and export path are already in place for a validated model.
