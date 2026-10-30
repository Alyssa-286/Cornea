from __future__ import annotations

import numpy as np
from PIL import Image

from cornea_ml.features import extract_features, feature_matrix, preprocess_rgb


def test_rgb_preprocessing_and_feature_extraction_are_deterministic(tmp_path):
    pixels = np.zeros((80, 96, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(96, dtype=np.uint8)[None, :] * 2
    pixels[:, :, 1] = np.arange(80, dtype=np.uint8)[:, None] * 3
    pixels[20:45, 30:60, 2] = 230
    image = Image.fromarray(pixels, mode="RGB")
    rgb = preprocess_rgb(image)
    assert rgb.shape == (128, 128, 3)
    assert not np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
    first, quality = extract_features(image, tmp_path / "diagnostic.png")
    second, _ = extract_features(image)
    assert first.keys() == second.keys()
    assert len(first) >= 400
    for key in first:
        assert (np.isnan(first[key]) and np.isnan(second[key])) or np.isclose(first[key], second[key])
    matrix, names = feature_matrix([first, second])
    assert matrix.shape == (2, len(names))
    assert quality["feature_count"] == len(names)
