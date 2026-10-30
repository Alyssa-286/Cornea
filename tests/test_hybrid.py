from __future__ import annotations

import numpy as np

from cornea_ml.hybrid import HybridAClassifier, OOFStacker, select_probability_fusion_weight
from cornea_ml.models import CandidateSpec


def test_hybrid_a_and_training_only_probability_fusion():
    y = np.array(["h7"] * 4 + ["hm7"] * 4 + ["m7"] * 4)
    hand = np.column_stack([np.arange(12), np.arange(12) % 3]).astype(float)
    embeds = np.column_stack([y == "h7", y == "hm7", y == "m7"]).astype(float)
    hybrid = HybridAClassifier(hand_feature_count=2, n_components=4, params={"inverse_regularization": 1.0, "max_iter": 200})
    hybrid.fit(hand, embeds, y)
    assert hybrid.predict_proba(hand, embeds).shape == (12, 3)
    p_hand = np.eye(3)[np.array([0] * 4 + [1] * 4 + [2] * 4)]
    p_embed = np.full((12, 3), 1 / 3)
    weight, scores = select_probability_fusion_weight(p_hand, p_embed, y, ["h7", "hm7", "m7"])
    assert weight == 0.5  # tied perfect scores choose the most balanced blend
    assert scores[weight] == 1.0
    assert set(scores) == {0.0, 0.25, 0.5, 0.75, 1.0}


def test_oof_stacker_builds_training_only_meta_features():
    rng = np.random.default_rng(12)
    y = np.array(["h7"] * 6 + ["hm7"] * 6 + ["m7"] * 6)
    x = np.stack([rng.normal(i // 6, 0.2, 5) for i in range(len(y))])
    groups = np.array([f"g{i}" for i in range(len(y))])
    specs = (
        CandidateSpec("majority_baseline", ({},), "numpy"),
        CandidateSpec("numpy_logistic", ({"inverse_regularization": 1.0},), "numpy"),
    )
    stacker = OOFStacker(specs, folds=3, seed=3).fit(x, y, groups)
    assert stacker.meta_features_.shape == (len(y), 6)
    assert stacker.predict_proba(x[:3]).shape == (3, 3)
