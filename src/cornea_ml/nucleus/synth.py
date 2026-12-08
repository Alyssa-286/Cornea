"""Mechanism-based synthesis of graded nuclear damage in DAPI images of corneal endothelium.

Why: the Nucleus dataset contains no MILD / MODERATE / SEVERE examples (no expert grades; the measured nuclear signal
is control-like, see reports/FINAL_RESULTS_AND_PERFORMANCE_ANALYSIS.md). To train and benchmark a four-class grader we
synthesise damage on every real image, at controlled, documented intensities. Each synthetic image keeps its real
parent's acquisition (magnification, background, chromatin texture, noise), so only the damage differs.

Damage mechanisms (literature: endothelial cell loss and polymegathism/pleomorphism - Li 2025 doi:10.1038/s41746-025-02239-0;
apoptotic nuclear condensation (pyknosis) and fragmentation (karyorrhexis) - Cho 1999 PMID 10102288; Hoechst/DAPI nuclear
counting as an ECD surrogate - Ninotta 2026 doi:10.1038/s41598-026-35103-6):

  loss         nuclei removed, spatially clustered (denuded patches) + a uniform component  -> lower density, gaps
  enlarge      survivors next to removed cells spread (compensatory enlargement)             -> polymegathism
  pleomorphism per-nucleus random scale / elongation                                        -> nuclear size variation
  pyknosis     nuclei shrink to 40-60 %, brighter, homogeneous chromatin                    -> condensed nuclei
  karyorrhexis nucleus replaced by 3-7 small bright fragments                               -> apoptotic bodies
  irregular    smooth elastic warp of the nuclear outline                                   -> lobulated nuclei
  fading       DAPI intensity reduced (karyolysis)                                           -> dim nuclei

CONTROL images are produced by the SAME pipeline with every damage rate at zero ("null-damage resynthesis"): a random
subset of nuclei is erased and pasted back unchanged, so compositing artefacts occur in every class and cannot serve as
a shortcut. The severity grade of a synthetic image is DEFINED by its damage parameters (table LEVELS); these are
synthetic-benchmark labels, not expert grades.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from .severity_rules import segment

SYNTH_VERSION = "nucleus-damage-synth-1.0"
CLASSES = ("Control", "Mild", "Moderate", "Severe")

# Per-level parameter ranges (uniform sampling). Ranges are disjoint for the dominant mechanisms (loss, pyknosis,
# karyorrhexis) so every grade is defined; secondary mechanisms overlap, as in tissue.
LEVELS: dict[str, dict[str, tuple[float, float]]] = {
    "Control":  dict(loss=(0.0, 0.0),   cluster=(0.0, 0.0), enlarge=(1.0, 1.0),   pleo=(0.0, 0.0),
                     pyk=(0.0, 0.0),    frag=(0.0, 0.0),    irregular=(0.0, 0.0), fade=(0.0, 0.0)),
    "Mild":     dict(loss=(0.08, 0.16), cluster=(0.3, 0.6), enlarge=(1.05, 1.15), pleo=(0.06, 0.12),
                     pyk=(0.03, 0.07),  frag=(0.02, 0.05),  irregular=(0.04, 0.10), fade=(0.0, 0.03)),
    "Moderate": dict(loss=(0.25, 0.38), cluster=(0.4, 0.7), enlarge=(1.15, 1.30), pleo=(0.12, 0.22),
                     pyk=(0.09, 0.15),  frag=(0.06, 0.11),  irregular=(0.10, 0.20), fade=(0.03, 0.08)),
    "Severe":   dict(loss=(0.48, 0.65), cluster=(0.5, 0.8), enlarge=(1.30, 1.50), pleo=(0.22, 0.35),
                     pyk=(0.17, 0.26),  frag=(0.13, 0.20),  irregular=(0.20, 0.32), fade=(0.08, 0.15)),
}
NULL_RESYNTH_FRACTION = 0.25   # fraction of nuclei erased and re-pasted unchanged, in EVERY class


@dataclass
class DamageParams:
    level: str
    loss: float
    cluster: float
    enlarge: float
    pleo: float
    pyk: float
    frag: float
    irregular: float
    fade: float


def sample_params(level: str, rng: np.random.Generator) -> DamageParams:
    rngs = LEVELS[level]
    return DamageParams(level=level, **{k: float(rng.uniform(*v)) for k, v in rngs.items()})


def _background(img: np.ndarray, fg: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Plausible cell-free background: normalised convolution of non-nuclear pixels + matched noise."""
    w = (~fg).astype(np.float32)
    out = np.empty_like(img)
    for c in range(img.shape[2]):
        num = ndimage.gaussian_filter(img[..., c] * w, sigma)
        den = ndimage.gaussian_filter(w, sigma)
        smooth = num / np.maximum(den, 1e-4)
        resid = (img[..., c] - smooth)[~fg]
        sd = float(np.std(resid)) if resid.size > 100 else 0.0
        noise = ndimage.gaussian_filter(rng.normal(0.0, sd * 1.6, img.shape[:2]).astype(np.float32), 0.7)
        out[..., c] = np.clip(smooth + noise, 0, 1)
    return out


def _warp_patch(patch: np.ndarray, alpha: np.ndarray, scale_y: float, scale_x: float, angle: float,
                elastic: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Affine (scale + rotation about the centre) + smooth elastic warp of a nucleus patch and its alpha."""
    h, w = alpha.shape
    cy, cx = (h - 1) / 2, (w - 1) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    y0, x0 = yy - cy, xx - cx
    ca, sa = np.cos(angle), np.sin(angle)
    # inverse map: output -> input coordinates
    yr = (ca * y0 - sa * x0) / scale_y
    xr = (sa * y0 + ca * x0) / scale_x
    ys = ca * yr + sa * xr + cy
    xs = -sa * yr + ca * xr + cx
    if elastic > 0:
        s = max(h, w) / 5
        dy = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), s)
        dx = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), s)
        norm = max(np.abs(dy).max(), np.abs(dx).max(), 1e-6)
        ys = ys + dy / norm * elastic
        xs = xs + dx / norm * elastic
    coords = np.stack([ys, xs])
    a = ndimage.map_coordinates(alpha, coords, order=1, mode="constant", cval=0.0)
    p = np.stack([ndimage.map_coordinates(patch[..., c], coords, order=1, mode="constant", cval=0.0)
                  for c in range(patch.shape[2])], -1)
    return p, a


def synthesize(img: np.ndarray, params: DamageParams, rng: np.random.Generator,
               labels: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """img: float32 HxWx3 in [0, 1] (DAPI in the blue channel). Returns the damaged image and a provenance record."""
    img = img.astype(np.float32)
    if labels is None:
        labels = segment(img[..., 2]).labels
    objs = ndimage.find_objects(labels)
    ids = [i + 1 for i, s in enumerate(objs) if s is not None]
    h, w = labels.shape
    if len(ids) < 3:
        return img.copy(), {"params": asdict(params), "nuclei": len(ids), "note": "too few nuclei; unchanged"}
    areas = ndimage.sum(np.ones_like(labels), labels, ids)
    cents = np.array(ndimage.center_of_mass(np.ones_like(labels), labels, ids))
    diam = float(np.sqrt(4 * np.median(areas) / np.pi))
    pad = max(3, int(round(diam * 0.12)))
    fg = ndimage.binary_dilation(labels > 0, iterations=pad)
    bg = _background(img, fg, sigma=max(4.0, diam * 0.8), rng=rng)
    n = len(ids)

    # ---- choose the fate of every nucleus --------------------------------------------------------------------------
    fate = np.array(["keep"] * n, dtype=object)
    if params.loss > 0:
        # spatially clustered loss: lesion centres with Gaussian removal probability + uniform component
        n_les = rng.integers(1, 4)
        les = np.column_stack([rng.uniform(0, h, n_les), rng.uniform(0, w, n_les)])
        sig = rng.uniform(0.12, 0.25) * max(h, w)
        d2 = ((cents[:, None, :] - les[None]) ** 2).sum(-1).min(1)
        clustered = np.exp(-d2 / (2 * sig ** 2))
        score = params.cluster * clustered / max(clustered.max(), 1e-6) + (1 - params.cluster) * rng.uniform(0, 1, n)
        score += rng.normal(0, 0.05, n)
        n_loss = int(round(params.loss * n))
        fate[np.argsort(-score)[:n_loss]] = "loss"
    alive = np.where(fate == "keep")[0]
    for name, rate in (("pyk", params.pyk), ("frag", params.frag), ("irregular", params.irregular),
                       ("fade", params.fade)):
        k = int(round(rate * n))
        cand = np.where(fate == "keep")[0]
        if k and len(cand):
            fate[rng.choice(cand, size=min(k, len(cand)), replace=False)] = name
    # null-damage resynthesis on a random subset of the still-unchanged nuclei (all classes)
    cand = np.where(fate == "keep")[0]
    k = int(round(NULL_RESYNTH_FRACTION * len(cand)))
    if k:
        fate[rng.choice(cand, size=k, replace=False)] = "repaste"

    # compensatory enlargement for survivors close to removed nuclei
    lost_c = cents[fate == "loss"]
    near_loss = np.zeros(n, bool)
    if len(lost_c):
        d_lost = np.sqrt(((cents[:, None, :] - lost_c[None]) ** 2).sum(-1)).min(1)
        near_loss = d_lost < 2.2 * diam

    # pleomorphism and enlargement both alter kept nuclei -> those are re-rendered too
    changed = (fate != "keep") | (params.pleo > 0) & (rng.uniform(0, 1, n) < 0.6) | (near_loss & (params.enlarge > 1))
    out = img.copy()
    # erase every changed nucleus (dilated union) and fill with plausible background
    changed_ids = np.array(ids)[changed]
    erase = ndimage.binary_dilation(np.isin(labels, changed_ids), iterations=pad)
    soft = ndimage.gaussian_filter(erase.astype(np.float32), max(1.0, pad / 2))[..., None]
    soft = np.clip(soft * 1.5, 0, 1)
    out = out * (1 - soft) + bg * soft

    counts = {k: int((fate == k).sum()) for k in ("loss", "pyk", "frag", "irregular", "fade", "repaste")}
    counts["kept_unchanged"] = int((~changed).sum())
    # ---- paste transformed nuclei back -----------------------------------------------------------------------------
    layer = np.zeros_like(out)
    alpha_acc = np.zeros((h, w), np.float32)
    for i in np.where(changed)[0]:
        if fate[i] == "loss":
            continue
        sl = objs[ids[i] - 1]
        m = 1.6  # margin so enlarged / warped nuclei fit
        cy, cx = cents[i]
        ph = int((sl[0].stop - sl[0].start) * m / 2) + pad + 2
        pw = int((sl[1].stop - sl[1].start) * m / 2) + pad + 2
        y0, y1 = int(max(0, cy - ph)), int(min(h, cy + ph))
        x0, x1 = int(max(0, cx - pw)), int(min(w, cx + pw))
        mask = (labels[y0:y1, x0:x1] == ids[i]).astype(np.float32)
        alpha = np.clip(ndimage.gaussian_filter(ndimage.binary_dilation(mask > 0, iterations=1).astype(np.float32),
                                                0.8), 0, 1)
        patch = img[y0:y1, x0:x1] - bg[y0:y1, x0:x1]  # nucleus signal above background
        patch = np.clip(patch, 0, None)
        sy = sx = 1.0
        angle = float(rng.uniform(0, np.pi))
        elastic = 0.0
        gain = 1.0
        if params.pleo > 0:
            s = float(np.exp(rng.normal(0, params.pleo)))
            e = float(np.exp(rng.normal(0, params.pleo * 0.6)))
            sy, sx = s * e, s / e
        if near_loss[i] and params.enlarge > 1:
            f = float(rng.uniform(1.0, params.enlarge))
            sy, sx = sy * f, sx * f
        kind = fate[i]
        if kind == "repaste":
            sy = sx = 1.0
            angle = 0.0
        if kind == "pyk":
            f = float(rng.uniform(0.4, 0.6))
            sy, sx = f, f * float(rng.uniform(0.85, 1.15))
            gain = float(rng.uniform(1.4, 1.9))
            patch = ndimage.gaussian_filter(patch, (1.2, 1.2, 0))  # condensed, homogeneous chromatin
        if kind == "irregular":
            elastic = float(rng.uniform(0.15, 0.28)) * diam
        if kind == "fade":
            gain = float(rng.uniform(0.3, 0.6))
        if kind == "frag":
            p2, a2 = _fragments(patch, mask, diam, rng)
        else:
            if angle == 0.0 and sy == 1.0 and sx == 1.0 and elastic == 0.0:
                p2, a2 = patch, alpha
            else:
                p2, a2 = _warp_patch(patch, alpha, sy, sx, angle if kind != "repaste" else 0.0, elastic, rng)
            p2 = p2 * gain
        sub = layer[y0:y1, x0:x1]
        layer[y0:y1, x0:x1] = np.maximum(sub, p2 * a2[..., None])
        alpha_acc[y0:y1, x0:x1] = np.maximum(alpha_acc[y0:y1, x0:x1], a2)
    out = np.clip(out + layer, 0, 1)
    record = {"params": asdict(params), "nuclei": n, "diameter_px": round(diam, 1), "fates": counts,
              "synth_version": SYNTH_VERSION}
    return out.astype(np.float32), record


def _fragments(patch: np.ndarray, mask: np.ndarray, diam: float, rng: np.random.Generator
               ) -> tuple[np.ndarray, np.ndarray]:
    """Karyorrhexis: replace a nucleus with 3-7 small, bright, round chromatin fragments inside its footprint."""
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ys, xs = np.nonzero(mask > 0)
    if len(ys) == 0:
        return np.zeros_like(patch), np.zeros_like(mask)
    cy, cx = ys.mean(), xs.mean()
    peak = np.percentile(patch[mask > 0], 90, axis=0)
    k = int(rng.integers(3, 8))
    p = np.zeros_like(patch)
    a = np.zeros_like(mask)
    for _ in range(k):
        r = float(rng.uniform(0.09, 0.18)) * diam
        oy, ox = rng.normal(0, diam * 0.28, 2)
        g = np.exp(-(((yy - cy - oy) ** 2 + (xx - cx - ox) ** 2) / (2 * r ** 2)))
        bright = float(rng.uniform(1.1, 1.6))
        p = np.maximum(p, g[..., None] * peak[None, None, :] * bright)
        a = np.maximum(a, np.clip(g * 2, 0, 1))
    # chromatin speckle so fragments are not perfectly smooth blobs
    speckle = 1 + 0.35 * ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 0.8)
    p = p * np.clip(speckle, 0.4, 1.8)[..., None]
    return p, a


def acquisition_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Same-distribution acquisition variation applied to EVERY class (gamma, gain, blur, noise)."""
    x = np.clip(img, 0, 1) ** float(rng.uniform(0.85, 1.15))
    x = x * float(rng.uniform(0.85, 1.15))
    if rng.uniform() < 0.5:
        x = ndimage.gaussian_filter(x, (float(rng.uniform(0.3, 1.0)),) * 2 + (0,))
    x = x + rng.normal(0, float(rng.uniform(0.0, 0.015)), x.shape)
    return np.clip(x, 0, 1).astype(np.float32)
