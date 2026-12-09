"""Research-derived PROVISIONAL four-class severity grading of Nucleus (DAPI) images.

Protocol: docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md (rubric version RUBRIC_VERSION).

What is measured (DAPI channel only - the exports carry no junction/actin channel):
  * nuclei segmentation: background-subtracted Otsu threshold + distance-transform watershed;
  * SCALE-FREE indicators (comparable across 40X/63X and zoom settings, because each is a ratio of image lengths):
      spacing_index      median nearest-neighbour (NN) distance / median nuclear equivalent diameter
                         (cells spread out after cell loss -> higher; ECD/enlargement surrogate)
      spacing_cv         coefficient of variation of NN distances (disorder; polymegathism proxy)
      gap_fraction       fraction of the field farther than 2 x median NN distance from any nucleus (cell-free regions)
      area_cv            CV of nuclear area (nuclear pleomorphism)
      irregular_fraction fraction of nuclei with solidity < 0.85 (irregular / lobulated nuclei)
      condensed_fraction fraction of nuclei < 0.5 x median area AND > 1.5 x median intensity (condensation / pyknosis)
      fragment_ratio     small DAPI fragments (8-25 % of median nuclear area) per nucleus (fragmentation)
  * CALIBRATED nuclear density (nuclei / mm^2) only when the physical pixel size is known (H1 CZI metadata). Reported
    with the Japanese Corneal Society ECD band (Kinoshita 2014) for information; NOT used for the grade because those
    thresholds are clinical (human, in vivo) and calibration exists for one series only.

Grade = damage points from the indicators, each scored against the untreated-control reference distribution
(robust z = (x - median) / (1.4826 * MAD); z > 2 -> 1 point, z > 4 -> 2 points; leave-one-out for reference images).
Points: 0-1 CONTROL, 2-4 MILD, 5-7 MODERATE, >= 8 SEVERE. These cut-offs are PROPOSED for this project, not published.
INSUFFICIENT_EVIDENCE when the image cannot support the measurement (non-standard export, too few nuclei, nuclei
too small to resolve, poor focus). Nothing here is ground truth; every grade requires expert review.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

RUBRIC_VERSION = "nucleus-provisional-rubric-1.0"
GRADES = ("CONTROL", "MILD", "MODERATE", "SEVERE")
INSUFFICIENT = "INSUFFICIENT_EVIDENCE"
# indicator -> direction of damage (+1: larger is worse)
INDICATORS = {
    "spacing_index": +1, "spacing_cv": +1, "gap_fraction": +1, "area_cv": +1,
    "irregular_fraction": +1, "condensed_fraction": +1, "fragment_ratio": +1,
}
POINT_CUTS = (2.0, 4.0)          # robust-z thresholds for 1 and 2 points
GRADE_CUTS = (2, 5, 8)           # points: <2 CONTROL, 2-4 MILD, 5-7 MODERATE, >=8 SEVERE
MIN_NUCLEI = 15                  # high-zoom 63X fields hold ~15-20 whole nuclei; < 30 lowers confidence
LOW_N = 30
# minimum robust SD per indicator (project choice): indicators that are ~0 in every reference image would otherwise
# turn trivial values into huge z-scores. Units are the indicator's own (fractions or ratios).
MIN_SD = {"gap_fraction": 0.01, "condensed_fraction": 0.02, "fragment_ratio": 0.02}
MIN_MEDIAN_AREA_PX = 40          # below this, nuclei are not resolved well enough for shape measurements
JCS_BANDS = ((2000, "Normal (>= 2000)"), (1000, "Grade 1 (1000-2000)"), (500, "Grade 2 (500-1000)"), (0, "Grade 3 (< 500)"))


@dataclass
class Segmentation:
    labels: np.ndarray
    plane: np.ndarray
    fragments: int
    notes: list[str] = field(default_factory=list)


def dapi_plane(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    return arr[..., 2] / 255.0


def segment(plane: np.ndarray, debug: dict | None = None) -> Segmentation:
    """Segment DAPI nuclei. If `debug` is a dict it receives the intermediate arrays (for documentation figures);
    the result is identical with or without it."""
    from skimage.feature import peak_local_max
    from skimage.filters import threshold_otsu
    from skimage.measure import label as sk_label
    from skimage.morphology import remove_small_objects
    from skimage.segmentation import watershed

    background = ndimage.gaussian_filter(plane, 50)
    flat = np.clip(plane - background, 0, None)
    if flat.max() <= 0:
        return Segmentation(np.zeros_like(plane, dtype=np.int32), plane, 0, ["empty image"])
    root = np.sqrt(flat)  # compresses bright chromatin so dim nuclei pass the threshold too

    def _mask(sigma: float, close_r: int) -> np.ndarray:
        s = ndimage.gaussian_filter(root, sigma)
        m = s > threshold_otsu(s)
        if close_r > 0:
            m = ndimage.binary_closing(m, structure=_disk(close_r))
        m = ndimage.binary_fill_holes(m)
        return ndimage.binary_opening(m, structure=_disk(1))

    def _typical(m: np.ndarray) -> float | None:
        a = np.bincount(sk_label(m).ravel())[1:]
        a = a[a >= 30].astype(float)
        if len(a) == 0:
            return None
        order = np.sort(a)  # area-weighted median: fragments of textured nuclei cannot dominate the estimate
        cum = np.cumsum(order) / order.sum()
        return float(order[np.searchsorted(cum, 0.5)])

    # pass 1: coarse mask -> typical nuclear size (area-weighted, so chromatin fragments cannot dominate). No iterative
    # refinement: a larger estimate means more closing, which merges touching nuclei and inflates the estimate again.
    coarse_mask = _mask(3.0, 3)
    typical = _typical(coarse_mask)
    if typical is None:
        return Segmentation(np.zeros_like(plane, dtype=np.int32), plane, 0, ["no foreground"])
    # cap with the distance-transform peak height (~ one nuclear radius even when nuclei touch and form a network)
    cdt = ndimage.distance_transform_edt(coarse_mask)
    cpk = peak_local_max(cdt, min_distance=5, threshold_abs=3, exclude_border=False)
    if len(cpk) >= 5:
        r90 = float(np.percentile(cdt[tuple(cpk.T)], 90))
        cap_area = np.pi * (1.2 * r90) ** 2
        typical = min(typical, cap_area)
    diam = float(np.sqrt(4 * typical / np.pi))
    # pass 2: smoothing and closing scaled to the nucleus, so one nucleus stays one object at any zoom
    mask = _mask(max(1.5, diam / 12), max(1, int(round(diam / 10))))
    pieces = sk_label(mask)
    areas = np.bincount(pieces.ravel())[1:]
    frag_lo, frag_hi = 0.08 * typical, 0.25 * typical
    fragments = int(((areas >= max(frag_lo, 4)) & (areas < frag_hi)).sum())
    mask = remove_small_objects(mask, max_size=max(int(frag_hi), 8))
    dist = ndimage.gaussian_filter(ndimage.distance_transform_edt(mask), max(1.0, diam / 15))
    peaks = peak_local_max(dist, min_distance=max(int(diam * 0.6), 3), threshold_abs=diam * 0.12,
                           labels=sk_label(mask), exclude_border=False)
    markers = np.zeros_like(dist, dtype=np.int32)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    labels = watershed(-dist, markers, mask=mask).astype(np.int32)
    if debug is not None:
        debug.update(background_subtracted=flat, sqrt_flat=root, coarse_mask=coarse_mask, final_mask=mask,
                     smoothed_distance=dist, peaks=peaks, typical_area_px=typical, diameter_px=diam,
                     sigma=max(1.5, diam / 12), closing_radius=max(1, int(round(diam / 10))),
                     min_peak_distance=max(int(diam * 0.6), 3))
    return Segmentation(labels, plane, fragments, [f"typical nuclear diameter {diam:.1f} px"])


def _disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def measure(seg: Segmentation, pixel_size_um: float | None) -> dict[str, Any]:
    from skimage.measure import regionprops

    props = [p for p in regionprops(seg.labels, intensity_image=seg.plane) if p.area >= 8]
    h, w = seg.labels.shape
    out: dict[str, Any] = {"nuclei_count": len(props)}
    if len(props) < 3:
        return out
    areas = np.array([p.area for p in props], dtype=float)
    inten = np.array([p.mean_intensity for p in props], dtype=float)
    solid = np.array([p.solidity for p in props], dtype=float)
    cents = np.array([p.centroid for p in props], dtype=float)
    # exclude nuclei touching the border from shape statistics
    inner = np.array([p.bbox[0] > 0 and p.bbox[1] > 0 and p.bbox[2] < h and p.bbox[3] < w for p in props])
    a_in = areas[inner] if inner.sum() >= 10 else areas
    med_a = float(np.median(a_in))
    eq_d = float(np.sqrt(4 * med_a / np.pi))
    d, _ = cKDTree(cents).query(cents, k=2)
    nn = d[:, 1]
    med_nn = float(np.median(nn))
    # gap fraction: distance of every pixel (subsampled grid) to the nearest centroid, counted only inside the convex
    # hull of the detected nuclei (areas outside the imaged tissue or beyond its edge are not "cell-free")
    from scipy.spatial import ConvexHull
    from skimage.measure import points_in_poly
    yy, xx = np.mgrid[0:h:4, 0:w:4]
    grid = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
    try:
        hull = ConvexHull(cents)
        inside = points_in_poly(grid, cents[hull.vertices])
        grid = grid[inside] if inside.sum() > 100 else grid
    except Exception:  # degenerate geometry: fall back to the whole field
        pass
    gd, _ = cKDTree(cents).query(grid, k=1)
    med_i = float(np.median(inten))
    out.update({
        "median_nuclear_area_px": med_a,
        "nuclear_eq_diameter_px": eq_d,
        "spacing_index": med_nn / eq_d if eq_d > 0 else float("nan"),
        "spacing_cv": float(np.std(nn) / med_nn) if med_nn > 0 else float("nan"),
        "gap_fraction": float((gd > 2.0 * med_nn).mean()),
        "area_cv": float(np.std(a_in) / np.mean(a_in)),
        "irregular_fraction": float((solid < 0.85).mean()),
        "condensed_fraction": float(((areas < 0.5 * med_a) & (inten > 1.5 * med_i)).mean()),
        "fragment_ratio": float(seg.fragments / len(props)),
        "foreground_fraction": float((seg.labels > 0).mean()),
    })
    if pixel_size_um:
        mm2 = (h * pixel_size_um / 1000.0) * (w * pixel_size_um / 1000.0)
        dens = len(props) / mm2
        out["calibrated_nuclear_density_per_mm2"] = dens
        out["mean_nuclear_area_um2"] = med_a * pixel_size_um ** 2
        out["jcs_ecd_band_information_only"] = next(lbl for thr, lbl in JCS_BANDS if dens >= thr)
    return out


def focus_score(plane: np.ndarray) -> float:
    return float(ndimage.laplace(ndimage.gaussian_filter(plane, 1.0)).var() * 1e4)


@dataclass
class Reference:
    stats: dict[str, tuple[float, float]]  # indicator -> (median, robust sd)
    n: int


def build_reference(feature_rows: list[dict[str, Any]], exclude: str | None = None) -> Reference:
    rows = [r for r in feature_rows if r.get("_id") != exclude]
    stats = {}
    for k in INDICATORS:
        v = np.array([r[k] for r in rows if np.isfinite(r.get(k, np.nan))], dtype=float)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) * 1.4826
        floor = max(abs(med) * 0.10, MIN_SD.get(k, 1e-3))  # avoid a near-zero spread inflating z
        stats[k] = (med, max(mad, floor))
    return Reference(stats, len(rows))


def grade(features: dict[str, Any], ref: Reference) -> dict[str, Any]:
    zs, points, reasons = {}, 0, []
    for k, sign in INDICATORS.items():
        x = features.get(k)
        if x is None or not np.isfinite(x):
            continue
        med, sd = ref.stats[k]
        z = sign * (x - med) / sd
        zs[k] = round(float(z), 2)
        p = 2 if z > POINT_CUTS[1] else 1 if z > POINT_CUTS[0] else 0
        points += p
        if p:
            reasons.append(f"{k} {x:.3g} (z {z:+.1f}, +{p})")
    g = GRADES[0] if points < GRADE_CUTS[0] else GRADES[1] if points < GRADE_CUTS[1] else \
        GRADES[2] if points < GRADE_CUTS[2] else GRADES[3]
    # confidence: distance (in points) to the nearest grade boundary, scaled; capped by evidence strength
    bounds = [b - 0.5 for b in GRADE_CUTS]
    margin = min(abs(points - b) for b in bounds)
    confidence = min(0.9, 0.35 + 0.15 * margin)
    if features.get("nuclei_count", 0) < LOW_N:  # few nuclei -> noisy ratios
        confidence = min(confidence, 0.45)
    confidence = round(confidence, 2)
    soft = _soft_probabilities(points)
    return {"damage_points": points, "provisional_grade": g, "confidence": confidence, "robust_z": zs,
            "class_probabilities": soft, "reasons": reasons}


def _soft_probabilities(points: float) -> dict[str, float]:
    """Rule-derived grade likelihoods (a smooth version of the point cut-offs), NOT calibrated probabilities."""
    centres = np.array([0.0, 3.0, 6.0, 9.5])
    logits = -((points - centres) ** 2) / (2 * 1.5 ** 2)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {g: round(float(v), 4) for g, v in zip(GRADES, p)}


def assess(path: Path, pixel_size_um: float | None, standard_export: bool = True) -> dict[str, Any]:
    """Segment and measure one image; returns features + quality, without a grade (grading needs the reference)."""
    plane = dapi_plane(path)
    out: dict[str, Any] = {"focus_score": focus_score(plane), "saturated_fraction": float((plane >= 0.99).mean())}
    seg = segment(plane)
    out.update(measure(seg, pixel_size_um))
    problems = []
    if not standard_export:
        problems.append("non-standard export (crop / different format)")
    if out.get("nuclei_count", 0) < MIN_NUCLEI:
        problems.append(f"too few nuclei segmented ({out.get('nuclei_count', 0)} < {MIN_NUCLEI})")
    if out.get("median_nuclear_area_px", 0) < MIN_MEDIAN_AREA_PX:
        problems.append("nuclei too small to resolve shape (low magnification)")
    out["insufficient_reasons"] = problems
    out["_seg"] = seg
    return out


def overlay(seg: Segmentation, size: int = 512) -> Image.Image:
    from skimage.segmentation import find_boundaries

    # Display only: percentile contrast stretch + mild gamma and a bright blue-cyan LUT, so dim DAPI nuclei stay visible
    # on a dark UI and on projectors. Measurements and the model always use the raw plane.
    lo, hi = np.percentile(seg.plane, [1, 99.5])
    base = np.clip((seg.plane - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8
    rgb = np.stack([base * 0.35, base * 0.75, base], -1)
    b = find_boundaries(seg.labels, mode="outer")
    rgb[b] = (1.0, 0.8, 0.0)
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    img.thumbnail((size, size))
    return img
