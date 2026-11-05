"""Deterministic, microscopy-safe augmentation of the DAPI plane.

Every transform is a pure function of (parent plane, view spec, seed): there are no fitted parameters,
so generating views once per image and then selecting the views of each fold's *training* images is
identical to generating them inside the fold. Validation / test images are never augmented.

Allowed: dihedral rotations/flips (exact, lossless at pixel level), small rotations (+-5..15 deg, reflect
padding so no black corners), mild translation (<=4 % reflect), mild zoom (<=10 %), mild brightness/contrast
(<=10 %), mild Gaussian noise (sigma <= 0.01). Not used: hue shifts, channel swaps, elastic deformation,
aggressive crops or anything that changes nuclear shape beyond a rigid/similarity transform.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

CANONICAL_SIZE = 512  # working resolution for augmentation, features and saved training copies


@dataclass(frozen=True)
class ViewSpec:
    name: str
    k90: int = 0              # number of 90-degree counter-clockwise rotations
    flip: str = ""            # "", "h", "v"
    angle: float = 0.0        # small rotation in degrees (applied after dihedral)
    shift: float = 0.0        # max |translation| as a fraction of side (random sign/amount within)
    zoom: float = 1.0         # >1 zooms in (centre crop then resize back)
    brightness: float = 0.0   # max relative brightness change (random within +-)
    contrast: float = 0.0     # max relative contrast change (random within +-)
    noise: float = 0.0        # Gaussian sigma in [0,1] intensity units

    def describe(self) -> str:
        parts = []
        if self.flip:
            parts.append({"h": "horizontal flip", "v": "vertical flip"}[self.flip])
        if self.k90:
            parts.append(f"rotate {90 * self.k90} deg")
        if self.angle:
            parts.append(f"rotate {self.angle:+g} deg (reflect)")
        if self.shift:
            parts.append(f"translate <= {self.shift:.0%}")
        if self.zoom != 1.0:
            parts.append(f"zoom x{self.zoom:g}")
        if self.brightness:
            parts.append(f"brightness +-{self.brightness:.0%}")
        if self.contrast:
            parts.append(f"contrast +-{self.contrast:.0%}")
        if self.noise:
            parts.append(f"gaussian noise sigma {self.noise:g}")
        return ", ".join(parts) or "identity"


# Full catalogue (shown in the preview / report)
CATALOGUE: tuple[ViewSpec, ...] = (
    ViewSpec("rot90", k90=1), ViewSpec("rot180", k90=2), ViewSpec("rot270", k90=3),
    ViewSpec("hflip", flip="h"), ViewSpec("vflip", flip="v"),
    ViewSpec("hflip_rot90", flip="h", k90=1), ViewSpec("vflip_rot90", flip="v", k90=1),
    ViewSpec("rot_p5", angle=5), ViewSpec("rot_m5", angle=-5), ViewSpec("rot_p10", angle=10),
    ViewSpec("rot_m10", angle=-10), ViewSpec("rot_p15", angle=15), ViewSpec("rot_m15", angle=-15),
    ViewSpec("translate", shift=0.04), ViewSpec("zoom", zoom=1.08),
    ViewSpec("brightness", brightness=0.10), ViewSpec("contrast", contrast=0.10), ViewSpec("noise", noise=0.01),
)

# Training policies evaluated in the benchmark (number of views per original training image)
POLICIES: dict[str, tuple[ViewSpec, ...]] = {
    "none": (),
    "dihedral4": (ViewSpec("rot90", k90=1), ViewSpec("rot180", k90=2), ViewSpec("rot270", k90=3), ViewSpec("hflip", flip="h")),
    "standard8": (
        ViewSpec("rot90", k90=1), ViewSpec("rot180", k90=2), ViewSpec("rot270", k90=3),
        ViewSpec("hflip", flip="h"), ViewSpec("vflip", flip="v"), ViewSpec("hflip_rot90", flip="h", k90=1),
        ViewSpec("rot_small_jitter", angle=10, brightness=0.08, contrast=0.08),
        ViewSpec("zoom_shift_noise", zoom=1.08, shift=0.03, noise=0.008),
    ),
}
DEFAULT_POLICY = "standard8"


def view_seed(base_seed: int, parent_id: str, view_name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{parent_id}|{view_name}".encode()).hexdigest()
    return int(digest[:8], 16)


def apply_view(plane: np.ndarray, spec: ViewSpec, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply one view to a float32 [0,1] square plane. Returns (plane, realised parameters)."""
    rng = np.random.default_rng(seed)
    out = plane.astype(np.float32)
    realised: dict[str, Any] = {}
    if spec.flip == "h":
        out = out[:, ::-1]
    elif spec.flip == "v":
        out = out[::-1, :]
    if spec.k90:
        out = np.rot90(out, spec.k90)
    if spec.angle:
        angle = float(spec.angle) * (1 if spec.name.startswith("rot_") and not spec.name.startswith("rot_small") else rng.choice([-1, 1]))
        if spec.name.startswith("rot_small"):
            angle = float(rng.uniform(-spec.angle, spec.angle))
        out = ndimage.rotate(out, angle, reshape=False, order=1, mode="reflect")
        realised["angle_deg"] = round(angle, 3)
    if spec.zoom != 1.0:
        side = out.shape[0]
        crop = int(round(side / spec.zoom))
        o = (side - crop) // 2
        sub = np.ascontiguousarray(out[o:o + crop, o:o + crop])
        out = np.asarray(Image.fromarray(sub, mode="F").resize((side, side), Image.Resampling.BICUBIC), dtype=np.float32)
        realised["zoom"] = spec.zoom
    if spec.shift:
        side = out.shape[0]
        dy, dx = (rng.uniform(-spec.shift, spec.shift, size=2) * side).round(1)
        out = ndimage.shift(out, (dy, dx), order=1, mode="reflect")
        realised["shift_px"] = [float(dy), float(dx)]
    if spec.brightness:
        factor = float(1 + rng.uniform(-spec.brightness, spec.brightness))
        out = out * factor
        realised["brightness_factor"] = round(factor, 4)
    if spec.contrast:
        factor = float(1 + rng.uniform(-spec.contrast, spec.contrast))
        mean = float(out.mean())
        out = (out - mean) * factor + mean
        realised["contrast_factor"] = round(factor, 4)
    if spec.noise:
        out = out + rng.normal(0.0, spec.noise, size=out.shape).astype(np.float32)
        realised["noise_sigma"] = spec.noise
    return np.clip(np.ascontiguousarray(out), 0.0, 1.0).astype(np.float32), realised


def generate_views(plane: np.ndarray, parent_id: str, policy: str = DEFAULT_POLICY, seed: int = 42) -> list[tuple[ViewSpec, np.ndarray, int, dict[str, Any]]]:
    views = []
    for spec in POLICIES[policy]:
        s = view_seed(seed, parent_id, spec.name)
        arr, realised = apply_view(plane, spec, s)
        views.append((spec, arr, s, realised))
    return views
