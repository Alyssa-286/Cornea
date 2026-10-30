"""Deterministic, channel-preserving microscopy descriptors."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

FEATURE_CONFIG = {
    "resize": [128, 128],
    "resampling": "Pillow LANCZOS",
    "intensity": "RGB channels converted to float32 in [0,1]; no per-image normalization",
    "glcm_levels": 16,
    "glcm_distances": [1, 2, 4],
    "glcm_angles_degrees": [0, 45, 90, 135],
    "gabor_orientations_degrees": [0, 45, 90, 135],
    "gabor_frequencies_cycles_per_pixel": [0.12, 0.22],
    "segmentation": "Otsu threshold on maximum RGB fluorescence channel; bright-structure Hu moments only; no cell-instance or polygon segmentation",
}


def preprocess_rgb(image: Image.Image, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    """Resize RGB input deterministically while retaining all three channels."""
    rgb = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    return np.asarray(rgb, dtype=np.float32) / 255.0


def _channel_summary(name: str, arr: np.ndarray) -> dict[str, float]:
    flat = arr.reshape(-1)
    result = {
        f"{name}_mean": float(np.mean(flat)),
        f"{name}_std": float(np.std(flat)),
        f"{name}_min": float(np.min(flat)),
        f"{name}_max": float(np.max(flat)),
        f"{name}_q10": float(np.quantile(flat, 0.10)),
        f"{name}_q25": float(np.quantile(flat, 0.25)),
        f"{name}_q50": float(np.quantile(flat, 0.50)),
        f"{name}_q75": float(np.quantile(flat, 0.75)),
        f"{name}_q90": float(np.quantile(flat, 0.90)),
        f"{name}_bright_fraction": float(np.mean(flat >= 0.90)),
    }
    hist, _ = np.histogram(flat, bins=32, range=(0.0, 1.0), density=False)
    prob = hist / max(hist.sum(), 1)
    nz = prob[prob > 0]
    result[f"{name}_entropy"] = float(-np.sum(nz * np.log2(nz)))
    return result


def _glcm_features(channel: np.ndarray, name: str) -> dict[str, float]:
    levels = int(FEATURE_CONFIG["glcm_levels"])
    quantized = np.clip((channel * levels).astype(np.int16), 0, levels - 1)
    h, w = quantized.shape
    result: dict[str, float] = {}
    offsets = {
        0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1),
    }
    ii, jj = np.indices((levels, levels))
    contrast_grid = (ii - jj) ** 2
    dissimilarity_grid = np.abs(ii - jj)
    homogeneity_grid = 1.0 / (1.0 + contrast_grid)
    for distance in FEATURE_CONFIG["glcm_distances"]:
        for angle, (dy0, dx0) in offsets.items():
            dy, dx = dy0 * distance, dx0 * distance
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            a = quantized[y0:y1, x0:x1].ravel()
            b = quantized[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
            codes = a * levels + b
            glcm = np.bincount(codes, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            glcm += glcm.T
            glcm /= max(glcm.sum(), 1.0)
            nz = glcm > 0
            entropy = -float(np.sum(glcm[nz] * np.log2(glcm[nz])))
            ma = float(np.sum(glcm * ii))
            mb = float(np.sum(glcm * jj))
            sa = math.sqrt(max(float(np.sum(glcm * (ii - ma) ** 2)), 1e-12))
            sb = math.sqrt(max(float(np.sum(glcm * (jj - mb) ** 2)), 1e-12))
            prefix = f"{name}_glcm_d{distance}_a{angle}"
            result[f"{prefix}_contrast"] = float(np.sum(glcm * contrast_grid))
            result[f"{prefix}_dissimilarity"] = float(np.sum(glcm * dissimilarity_grid))
            result[f"{prefix}_homogeneity"] = float(np.sum(glcm * homogeneity_grid))
            result[f"{prefix}_energy"] = float(np.sqrt(np.sum(glcm * glcm)))
            result[f"{prefix}_correlation"] = float(np.sum(glcm * (ii - ma) * (jj - mb)) / (sa * sb))
            result[f"{prefix}_entropy"] = entropy
    return result


def _gabor_kernel(size: int, theta: float, frequency: float) -> np.ndarray:
    radius = size // 2
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float64)
    xr = x * np.cos(theta) + y * np.sin(theta)
    yr = -x * np.sin(theta) + y * np.cos(theta)
    sigma = max(1.2, 0.56 / frequency)
    kernel = np.exp(-(xr * xr + 0.25 * yr * yr) / (2 * sigma * sigma)) * np.cos(2 * np.pi * frequency * xr)
    kernel -= kernel.mean()
    norm = np.sum(np.abs(kernel))
    return kernel / max(norm, 1e-12)


def _gabor_features(channel: np.ndarray, name: str) -> dict[str, float]:
    result: dict[str, float] = {}
    pad = 8
    padded = np.pad(channel.astype(np.float64), ((pad, pad), (pad, pad)), mode="reflect")
    h, w = channel.shape
    full_shape = (padded.shape[0] + 15 - 1, padded.shape[1] + 15 - 1)
    image_fft = np.fft.fft2(padded, s=full_shape)
    for degrees in FEATURE_CONFIG["gabor_orientations_degrees"]:
        theta = math.radians(degrees)
        for frequency in FEATURE_CONFIG["gabor_frequencies_cycles_per_pixel"]:
            kernel = _gabor_kernel(15, theta, frequency)
            response = np.fft.ifft2(image_fft * np.fft.fft2(kernel, s=full_shape)).real
            response = np.abs(response[14:14 + padded.shape[0], 14:14 + padded.shape[1]])
            response = response[pad:pad + h, pad:pad + w]
            prefix = f"{name}_gabor_o{degrees}_f{frequency:.2f}"
            result[f"{prefix}_mean"] = float(response.mean())
            result[f"{prefix}_std"] = float(response.std())
            result[f"{prefix}_q90"] = float(np.quantile(response, 0.90))
    return result


def _otsu_threshold(signal: np.ndarray) -> float:
    values = np.clip((signal * 255).astype(np.uint8), 0, 255)
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    prob = hist / max(hist.sum(), 1)
    omega = np.cumsum(prob)
    bins = np.arange(256, dtype=np.float64)
    mean = np.cumsum(prob * bins)
    total = mean[-1]
    denom = omega * (1.0 - omega)
    score = np.zeros_like(denom)
    valid = denom > 1e-12
    score[valid] = (total * omega[valid] - mean[valid]) ** 2 / denom[valid]
    return float(np.argmax(score) / 255.0)


def _hu_moments(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [float("nan")] * 7
    x = xs.astype(np.float64)
    y = ys.astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    m00 = float(len(xs))

    def eta(p: int, q: int) -> float:
        return float(np.sum((x ** p) * (y ** q)) / (m00 ** (1 + (p + q) / 2)))

    n20, n02, n11 = eta(2, 0), eta(0, 2), eta(1, 1)
    n30, n03, n12, n21 = eta(3, 0), eta(0, 3), eta(1, 2), eta(2, 1)
    vals = [
        n20 + n02,
        (n20 - n02) ** 2 + 4 * n11 ** 2,
        (n30 - 3 * n12) ** 2 + (3 * n21 - n03) ** 2,
        (n30 + n12) ** 2 + (n21 + n03) ** 2,
        (n30 - 3 * n12) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2)
        + (3 * n21 - n03) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2),
        (n20 - n02) * ((n30 + n12) ** 2 - (n21 + n03) ** 2)
        + 4 * n11 * (n30 + n12) * (n21 + n03),
        (3 * n21 - n03) * (n30 + n12) * ((n30 + n12) ** 2 - 3 * (n21 + n03) ** 2)
        - (n30 - 3 * n12) * (n21 + n03) * (3 * (n30 + n12) ** 2 - (n21 + n03) ** 2),
    ]
    return [float(-math.copysign(math.log10(abs(v)), v)) if v != 0 else 0.0 for v in vals]


def extract_features(image: Image.Image, diagnostic_path: str | Path | None = None) -> tuple[dict[str, float], dict[str, Any]]:
    """Extract a fixed-length vector and quality metadata from a fluorescence image."""
    rgb = preprocess_rgb(image)
    features: dict[str, float] = {}
    names = ("red", "green", "blue")
    for index, name in enumerate(names):
        channel = rgb[:, :, index]
        features.update(_channel_summary(name, channel))
        features.update(_glcm_features(channel, name))
        features.update(_gabor_features(channel, name))
    luminance = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    features.update(_channel_summary("luminance", luminance))
    features.update(_glcm_features(luminance, "luminance"))
    features.update(_gabor_features(luminance, "luminance"))

    signal = rgb.max(axis=2)
    threshold = _otsu_threshold(signal)
    mask = signal > threshold
    occupancy = float(mask.mean())
    segmentation_ok = 0.01 <= occupancy <= 0.90 and float(signal.std()) > 0.005
    features["bright_structure_occupancy"] = occupancy
    features["bright_structure_threshold"] = threshold
    if segmentation_ok:
        for i, value in enumerate(_hu_moments(mask), start=1):
            features[f"bright_structure_hu_{i}"] = value
    else:
        for i in range(1, 8):
            features[f"bright_structure_hu_{i}"] = float("nan")
        if diagnostic_path:
            diagnostic_path = Path(diagnostic_path)
            diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
            original = Image.fromarray(np.uint8(np.clip(rgb * 255, 0, 255))).resize((256, 128), Image.Resampling.NEAREST)
            mask_img = Image.fromarray(np.uint8(mask) * 255).resize((256, 128), Image.Resampling.NEAREST).convert("RGB")
            diagnostic = Image.new("RGB", (512, 150), "white")
            diagnostic.paste(original, (0, 0))
            diagnostic.paste(mask_img, (256, 0))
            ImageDraw.Draw(diagnostic).text((8, 132), f"RGB | Otsu mask; occupancy={occupancy:.4f}; threshold={threshold:.3f}", fill="black")
            diagnostic.save(diagnostic_path)
    quality = {
        "segmentation_ok": bool(segmentation_ok),
        "segmentation_method": FEATURE_CONFIG["segmentation"],
        "mask_occupancy": occupancy,
        "feature_count": len(features),
        "diagnostic_path": str(diagnostic_path) if diagnostic_path and not segmentation_ok else "",
    }
    return features, quality


def feature_matrix(rows: list[dict[str, float]], feature_names: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """Convert feature dictionaries into a deterministic matrix/schema."""
    names = feature_names or sorted({key for row in rows for key in row})
    x = np.array([[row.get(name, np.nan) for name in names] for row in rows], dtype=np.float64)
    return x, list(names)
