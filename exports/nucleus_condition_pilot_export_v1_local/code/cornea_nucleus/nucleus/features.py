"""Handcrafted Nucleus (DAPI) descriptors: intensity, GLCM, Gabor, LBP, HOG and nuclear morphology.

Morphology comes from an Otsu threshold + connected components on the smoothed DAPI plane. It is a
coarse bright-object segmentation, not validated instance segmentation: touching nuclei merge and
values are in pixels (no um calibration), so they depend on magnification.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ..features import _channel_summary, _gabor_features, _glcm_features, _otsu_threshold
from .imaging import resize_plane

HANDCRAFTED_CONFIG: dict[str, Any] = {
    "input": "DAPI plane at canonical 512 px, downsampled to 256 px (texture) / 512 px (morphology)",
    "intensity": "mean, std, min, max, quantiles, bright fraction, entropy",
    "glcm": "16 levels; distances 1,2,4; angles 0,45,90,135 (from cornea_ml.features)",
    "gabor": "4 orientations x 2 frequencies (from cornea_ml.features)",
    "lbp": "uniform LBP P=8 R=1 and R=2 histograms (10 bins each), rotation-invariant",
    "hog": "9-bin unsigned gradient-orientation histogram + cell-energy statistics (8x8 px cells)",
    "morphology": "Otsu on 2 px Gaussian-smoothed plane; components >= 20 px; area, eccentricity, circularity, solidity proxy, NN distance",
}


def _lbp_hist(plane: np.ndarray, radius: int) -> dict[str, float]:
    p = plane.astype(np.float64)
    h, w = p.shape
    c = p[radius:h - radius, radius:w - radius]
    codes = np.zeros(c.shape, dtype=np.int32)
    bits = np.zeros((8,) + c.shape, dtype=np.int8)
    for k in range(8):
        a = 2 * np.pi * k / 8
        dy, dx = -radius * np.sin(a), radius * np.cos(a)
        y0, x0 = np.arange(radius, h - radius)[:, None] + dy, np.arange(radius, w - radius)[None, :] + dx
        nb = ndimage.map_coordinates(p, [np.broadcast_to(y0, c.shape), np.broadcast_to(x0, c.shape)], order=1, mode="nearest")
        bits[k] = nb >= c
    transitions = np.sum(bits != np.roll(bits, 1, axis=0), axis=0)
    ones = bits.sum(axis=0)
    codes = np.where(transitions <= 2, ones, 9)  # uniform patterns 0..8, non-uniform 9
    hist = np.bincount(codes.ravel(), minlength=10).astype(np.float64)
    hist /= max(hist.sum(), 1)
    return {f"lbp_r{radius}_bin{i}": float(v) for i, v in enumerate(hist)}


def _hog(plane: np.ndarray) -> dict[str, float]:
    gy, gx = np.gradient(plane.astype(np.float64))
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    bins = np.minimum((ang / 20.0).astype(int), 8)
    hist = np.bincount(bins.ravel(), weights=mag.ravel(), minlength=9)
    hist /= max(hist.sum(), 1e-12)
    out = {f"hog_orient_bin{i}": float(v) for i, v in enumerate(hist)}
    h, w = mag.shape
    cells = mag[: h // 8 * 8, : w // 8 * 8].reshape(h // 8, 8, w // 8, 8).mean(axis=(1, 3))
    out.update({"hog_cell_energy_mean": float(cells.mean()), "hog_cell_energy_std": float(cells.std()),
                "hog_cell_energy_q90": float(np.quantile(cells, 0.9)),
                "hog_orientation_entropy": float(-np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))})
    return out


def _morphology(plane: np.ndarray) -> dict[str, float]:
    smooth = ndimage.gaussian_filter(plane.astype(np.float64), 2.0)
    thr = _otsu_threshold(np.clip(smooth, 0, 1))
    mask = smooth > thr
    mask = ndimage.binary_opening(mask, iterations=1)
    labels, n = ndimage.label(mask)
    out = {"morph_threshold": float(thr), "morph_foreground_fraction": float(mask.mean())}
    if n == 0:
        for k in ("count", "area_mean", "area_std", "area_cv", "area_median", "ecc_mean", "ecc_std", "circ_mean",
                  "circ_std", "solidity_mean", "nn_mean", "nn_cv", "intensity_cv_between", "texture_within_mean"):
            out[f"morph_{k}"] = float("nan")
        return out
    idx = np.arange(1, n + 1)
    areas = ndimage.sum_labels(np.ones_like(plane), labels, idx)
    keep = idx[areas >= 20]
    areas = areas[areas >= 20]
    if len(keep) == 0:
        return _morphology(np.zeros_like(plane))
    objects = ndimage.find_objects(labels)
    ecc, circ, solid, cents, mean_int, std_int = [], [], [], [], [], []
    for lab in keep:
        sl = objects[lab - 1]
        m = labels[sl] == lab
        ys, xs = np.nonzero(m)
        y, x = ys - ys.mean(), xs - xs.mean()
        cov = np.cov(np.vstack([x, y])) if len(xs) > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        ecc.append(float(np.sqrt(max(1 - ev[1] / max(ev[0], 1e-12), 0))))
        perim = float(np.sum(m & ~ndimage.binary_erosion(m)))
        area = float(m.sum())
        circ.append(float(min(4 * np.pi * area / max(perim, 1) ** 2, 1.5)))
        bbox = float(m.shape[0] * m.shape[1])
        solid.append(area / max(bbox, 1))
        cents.append((ys.mean() + sl[0].start, xs.mean() + sl[1].start))
        vals = plane[sl][m]
        mean_int.append(float(vals.mean()))
        std_int.append(float(vals.std()))
    cents_arr = np.array(cents)
    if len(cents_arr) > 1:
        d, _ = cKDTree(cents_arr).query(cents_arr, k=2)
        nn = d[:, 1]
    else:
        nn = np.array([np.nan])
    mean_int = np.array(mean_int)
    out.update({
        "morph_count": float(len(keep)), "morph_area_mean": float(areas.mean()), "morph_area_std": float(areas.std()),
        "morph_area_cv": float(areas.std() / max(areas.mean(), 1e-12)), "morph_area_median": float(np.median(areas)),
        "morph_ecc_mean": float(np.mean(ecc)), "morph_ecc_std": float(np.std(ecc)),
        "morph_circ_mean": float(np.mean(circ)), "morph_circ_std": float(np.std(circ)),
        "morph_solidity_mean": float(np.mean(solid)), "morph_nn_mean": float(np.nanmean(nn)),
        "morph_nn_cv": float(np.nanstd(nn) / max(np.nanmean(nn), 1e-12)) if np.isfinite(nn).any() else float("nan"),
        "morph_intensity_cv_between": float(mean_int.std() / max(mean_int.mean(), 1e-12)),
        "morph_texture_within_mean": float(np.mean(std_int)),
    })
    return out


def handcrafted_features(plane512: np.ndarray) -> dict[str, float]:
    small = resize_plane(plane512, 256)
    feats: dict[str, float] = {}
    feats.update(_channel_summary("dapi", small))
    feats.update(_glcm_features(small, "dapi"))
    feats.update(_gabor_features(resize_plane(plane512, 128), "dapi128"))
    feats.update(_lbp_hist(small, 1))
    feats.update(_lbp_hist(small, 2))
    feats.update(_hog(small))
    feats.update(_morphology(plane512))
    return feats


def handcrafted_matrix(planes: list[np.ndarray], names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    rows = [handcrafted_features(p) for p in planes]
    names = names or sorted(rows[0])
    return np.array([[r.get(n, np.nan) for n in names] for r in rows], dtype=np.float64), names
