"""Unit tests for the provisional rule-based severity grader (src/cornea_ml/nucleus/severity_rules.py)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from cornea_ml.nucleus import severity_rules as sr


def _synthetic(tmp_path, n_side=8, drop=0.0, seed=0, jitter=1.5, radius=9, size=320):
    """Regular lattice of bright discs on black (blue channel); `drop` removes a fraction (cell loss)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    step = size / n_side
    for i in range(n_side):
        for j in range(n_side):
            if rng.random() < drop:
                continue
            cy, cx = (i + 0.5) * step + rng.normal(0, jitter), (j + 0.5) * step + rng.normal(0, jitter)
            img[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2, 2] = 200
    p = tmp_path / f"syn_{n_side}_{drop}_{seed}.png"
    Image.fromarray(img).save(p)
    return p


def test_segmentation_counts_discs(tmp_path):
    m = sr.assess(_synthetic(tmp_path), None)
    assert 60 <= m["nuclei_count"] <= 66  # 64 discs, a few may touch the border
    assert not m["insufficient_reasons"]
    assert "calibrated_nuclear_density_per_mm2" not in m  # never calibrated without a pixel size


def test_calibrated_density_only_with_pixel_size(tmp_path):
    m = sr.assess(_synthetic(tmp_path), 0.5)
    field_mm2 = (320 * 0.5 / 1000) ** 2
    assert m["calibrated_nuclear_density_per_mm2"] == pytest.approx(m["nuclei_count"] / field_mm2)
    assert m["jcs_ecd_band_information_only"]


def test_cell_loss_raises_grade(tmp_path):
    refs = []
    for s in range(6):
        m = sr.assess(_synthetic(tmp_path, seed=s), None)
        m["_id"] = str(s)
        refs.append(m)
    ref = sr.build_reference(refs)
    healthy = sr.grade(sr.assess(_synthetic(tmp_path, seed=99), None), ref)
    damaged = sr.grade(sr.assess(_synthetic(tmp_path, drop=0.45, seed=7), None), ref)
    assert healthy["provisional_grade"] == "CONTROL"
    assert damaged["damage_points"] > healthy["damage_points"]
    assert damaged["provisional_grade"] in sr.GRADES[1:]
    assert set(damaged["class_probabilities"]) == set(sr.GRADES)
    assert sum(damaged["class_probabilities"].values()) == pytest.approx(1, abs=1e-3)


def test_blank_image_is_insufficient(tmp_path):
    p = tmp_path / "blank.png"
    Image.new("RGB", (128, 128)).save(p)
    m = sr.assess(p, None)
    assert m["insufficient_reasons"]


def test_grade_vocabulary_never_condition_labels():
    assert set(sr.GRADES) == {"CONTROL", "MILD", "MODERATE", "SEVERE"}
    assert not ({"Hypo", "Met", "Hypo+Met"} & set(sr.GRADES))
