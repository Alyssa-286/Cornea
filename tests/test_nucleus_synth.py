"""Tests for the mechanism-based nuclear damage synthesis (src/cornea_ml/nucleus/synth.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cornea_ml.nucleus.synth import CLASSES, LEVELS, acquisition_jitter, sample_params, synthesize  # noqa: E402


def _field(n_side: int = 9, size: int = 360, seed: int = 0) -> np.ndarray:
    """Regular monolayer of textured elliptical 'nuclei' on a dark background (blue channel)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size), np.float32)
    step = size / n_side
    for i in range(n_side):
        for j in range(n_side):
            cy, cx = (i + 0.5) * step + rng.normal(0, 2), (j + 0.5) * step + rng.normal(0, 2)
            m = ((yy - cy) / 13) ** 2 + ((xx - cx) / 9) ** 2 < 1
            img[m] = 0.55 + 0.1 * rng.random(m.sum())
    img = ndimage.gaussian_filter(img, 0.8) + rng.normal(0.03, 0.01, img.shape)
    rgb = np.zeros((size, size, 3), np.float32)
    rgb[..., 2] = np.clip(img, 0, 1)
    rgb[..., 0] = rgb[..., 1] = np.clip(img * 0.05, 0, 1)
    return rgb


def _count(img: np.ndarray) -> int:
    return int(ndimage.label(ndimage.gaussian_filter(img[..., 2], 1) > 0.3)[1])


def test_levels_are_ordered_on_dominant_mechanisms():
    for key in ("loss", "pyk", "frag"):
        hi_prev = -1.0
        for c in CLASSES:
            lo, hi = LEVELS[c][key]
            assert lo >= hi_prev - 1e-9, (key, c)
            hi_prev = hi


def test_control_keeps_every_nucleus_and_layout():
    img = _field()
    rng = np.random.default_rng(1)
    out, rec = synthesize(img, sample_params("Control", rng), rng)
    assert rec["fates"]["loss"] == 0 and rec["fates"]["pyk"] == 0 and rec["fates"]["frag"] == 0
    assert rec["fates"]["repaste"] > 0  # null-damage resynthesis happens in Control too
    assert abs(_count(out) - _count(img)) <= 2
    assert np.corrcoef(out[..., 2].ravel(), img[..., 2].ravel())[0, 1] > 0.9


@pytest.mark.parametrize("level", ["Mild", "Moderate", "Severe"])
def test_damage_removes_nuclei_in_proportion(level):
    img = _field()
    rng = np.random.default_rng(2)
    prm = sample_params(level, rng)
    out, rec = synthesize(img, prm, rng)
    n = rec["nuclei"]
    assert rec["fates"]["loss"] == round(prm.loss * n)
    assert out.shape == img.shape and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_severity_monotone_in_signal_coverage():
    img = _field()
    cover = []
    for c in CLASSES:
        rng = np.random.default_rng(3)
        out, _ = synthesize(img, sample_params(c, rng), rng)
        cover.append(float((out[..., 2] > 0.3).mean()))
    assert cover[0] > cover[1] > cover[2] > cover[3]


def test_deterministic_given_seed():
    img = _field()
    a, _ = synthesize(img, sample_params("Moderate", np.random.default_rng(5)), np.random.default_rng(6))
    b, _ = synthesize(img, sample_params("Moderate", np.random.default_rng(5)), np.random.default_rng(6))
    assert np.array_equal(a, b)


def test_acquisition_jitter_bounded():
    img = _field()
    out = acquisition_jitter(img, np.random.default_rng(0))
    assert out.shape == img.shape and 0.0 <= out.min() and out.max() <= 1.0
