"""Image loading and Nucleus-channel preprocessing.

Nucleus images are DAPI fluorescence exported as RGB JPEG: the signal is in the blue channel; red and
green carry only compression noise (inspected: mean < 3/255). Preprocessing therefore keeps the blue
channel as a single fluorescence plane. No hue changes or channel swaps are ever applied.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}

PREPROCESS_CONFIG: dict[str, Any] = {
    "channel": "blue (DAPI); for single-channel inputs the grey plane is used; RGBA alpha is discarded",
    "dtype": "float32 in [0, 1] (8-bit input divided by 255; 16-bit by 65535)",
    "aspect_ratio": "preserved: non-square images are centre-padded with zeros to square before resizing",
    "resize_resampling": "Pillow BOX (area) when downsampling",
    "contrast": "none applied to model input; percentile (1-99.5) stretch is used for display previews only",
    "denoising": "none (evaluated visually; JPEG noise is low and smoothing would blur nuclear edges)",
    "normalisation": "per-feature standardisation is fitted inside each training fold, never on validation data",
}


@dataclass
class ImageInfo:
    width: int
    height: int
    mode: str
    format: str
    channels: int
    bit_depth: int
    frames: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_BITS = {"1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8, "CMYK": 8, "I;16": 16, "I;16B": 16, "I;16L": 16, "I": 32, "F": 32, "LA": 8}


def open_image(source: str | Path | bytes) -> Image.Image:
    """Open the first frame of an image file or byte string and load it into memory."""
    handle = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else source
    with Image.open(handle) as im:
        im.seek(0)
        im.load()
        out = im.copy()
        out.format = im.format  # type: ignore[attr-defined]
    return out


def image_info(im: Image.Image) -> ImageInfo:
    return ImageInfo(
        width=int(im.size[0]), height=int(im.size[1]), mode=im.mode, format=str(getattr(im, "format", "") or ""),
        channels=len(im.getbands()), bit_depth=_BITS.get(im.mode, 8), frames=int(getattr(im, "n_frames", 1) or 1),
    )


def nucleus_plane(im: Image.Image) -> np.ndarray:
    """Return the DAPI plane as float32 in [0, 1] with the original resolution."""
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, dtype=np.float32)
        return np.clip(arr / (65535.0 if mode.startswith("I;16") else max(float(arr.max()), 1.0)), 0, 1)
    if mode == "F":
        arr = np.asarray(im, dtype=np.float32)
        return np.clip(arr / max(float(arr.max()), 1e-6), 0, 1)
    if mode in ("L", "1", "LA"):
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return rgb[:, :, 2].copy()


def pad_to_square(plane: np.ndarray) -> np.ndarray:
    h, w = plane.shape
    if h == w:
        return plane
    side = max(h, w)
    out = np.zeros((side, side), dtype=plane.dtype)
    y0, x0 = (side - h) // 2, (side - w) // 2
    out[y0:y0 + h, x0:x0 + w] = plane
    return out


def resize_plane(plane: np.ndarray, size: int) -> np.ndarray:
    """Aspect-preserving square resize of a [0,1] float plane."""
    square = pad_to_square(plane)
    if square.shape[0] == size:
        return square.astype(np.float32)
    img = Image.fromarray(np.uint8(np.clip(square * 255.0 + 0.5, 0, 255)))
    resample = Image.Resampling.BOX if square.shape[0] > size else Image.Resampling.BICUBIC
    return np.asarray(img.resize((size, size), resample), dtype=np.float32) / 255.0


def preprocess(im: Image.Image, size: int) -> np.ndarray:
    return resize_plane(nucleus_plane(im), size)


def plane_to_rgb_image(plane: np.ndarray) -> Image.Image:
    """Replicate the DAPI plane to 3 channels for ImageNet/DINOv2 encoders (no colour change of signal)."""
    g = np.uint8(np.clip(plane * 255.0 + 0.5, 0, 255))
    return Image.fromarray(np.stack([g, g, g], axis=2))


def plane_to_blue_image(plane: np.ndarray) -> Image.Image:
    """Render the DAPI plane back into the blue channel (how the source JPEGs look)."""
    b = np.uint8(np.clip(plane * 255.0 + 0.5, 0, 255))
    z = np.zeros_like(b)
    return Image.fromarray(np.stack([z, z, b], axis=2))


def display_stretch(plane: np.ndarray, low: float = 1.0, high: float = 99.5) -> np.ndarray:
    lo, hi = np.percentile(plane, [low, high])
    return np.clip((plane - lo) / max(hi - lo, 1e-6), 0, 1)


def quality_checks(plane: np.ndarray) -> dict[str, Any]:
    """Simple, documented image-quality indicators (not exclusion rules on their own)."""
    flat = plane.reshape(-1)
    saturated = float(np.mean(flat >= 0.999))
    dark = float(np.mean(flat <= 0.01))
    p99 = float(np.percentile(flat, 99))
    # Focus proxy: variance of a discrete Laplacian on a 512 px version.
    small = resize_plane(plane, 512)
    lap = (-4 * small[1:-1, 1:-1] + small[:-2, 1:-1] + small[2:, 1:-1] + small[1:-1, :-2] + small[1:-1, 2:])
    focus = float(lap.var())
    issues = []
    if p99 < 0.25:
        issues.append("low_signal (99th percentile < 0.25)")
    if saturated > 0.05:
        issues.append("saturation > 5% of pixels")
    if dark > 0.98:
        issues.append("almost entirely dark")
    return {"mean": float(flat.mean()), "std": float(flat.std()), "p99": p99, "saturated_fraction": saturated,
            "dark_fraction": dark, "laplacian_variance": focus, "quality_issues": "; ".join(issues)}
