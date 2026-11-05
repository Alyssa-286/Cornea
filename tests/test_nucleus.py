"""Nucleus module tests: loading, duplicates, manifest, augmentation, leakage, classes, ordinal, export."""

from __future__ import annotations

import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cornea_ml.nucleus import CONDITION_CLASSES, NUCLEUS_ROOT, PROJECT_ROOT, SEVERITY_CLASSES
from cornea_ml.nucleus import benchmark as bm
from cornea_ml.nucleus.augment import CATALOGUE, POLICIES, apply_view, generate_views, view_seed
from cornea_ml.nucleus.imaging import image_info, nucleus_plane, open_image, pad_to_square, preprocess, resize_plane
from cornea_ml.nucleus.inventory import (condition_for, hamming, max_dihedral_correlation, parse_magnification, phash_plane,
                                         read_csv)
from cornea_ml.nucleus.ordinal import CumulativeOrdinalClassifier, mean_absolute_ordinal_error, quadratic_weighted_kappa

MANIFEST = NUCLEUS_ROOT / "manifests" / "nucleus_image_manifest.csv"
AUG = NUCLEUS_ROOT / "manifests" / "nucleus_augmentation_manifest.csv"
EXPORT = PROJECT_ROOT / "exports" / "nucleus_final_export"


def _blob(mode: str, size=(64, 48), fmt="PNG") -> bytes:
    rng = np.random.default_rng(0)
    if mode == "RGB":
        arr = np.zeros(size[::-1] + (3,), np.uint8); arr[:, :, 2] = rng.integers(0, 255, size[::-1])
        im = Image.fromarray(arr)
    elif mode == "RGBA":
        arr = np.zeros(size[::-1] + (4,), np.uint8); arr[:, :, 2] = 200; arr[:, :, 3] = 255
        im = Image.fromarray(arr, "RGBA")
    elif mode == "L":
        im = Image.fromarray(rng.integers(0, 255, size[::-1]).astype(np.uint8))
    elif mode == "I;16":
        im = Image.fromarray(rng.integers(0, 65535, size[::-1]).astype(np.uint16))
    elif mode == "P":
        im = Image.fromarray(rng.integers(0, 255, size[::-1]).astype(np.uint8)).convert("P")
    buf = io.BytesIO(); im.save(buf, fmt); return buf.getvalue()


# ------------------------------------------------------------------ image loading / formats
@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "I;16", "P"])
def test_image_formats_load_to_unit_plane(mode):
    im = open_image(_blob(mode, fmt="TIFF" if mode == "I;16" else "PNG"))
    plane = nucleus_plane(im)
    assert plane.shape == (48, 64) and plane.dtype == np.float32
    assert 0.0 <= plane.min() and plane.max() <= 1.0
    assert image_info(im).channels >= 1


def test_blue_channel_is_the_nucleus_plane():
    arr = np.zeros((8, 8, 3), np.uint8); arr[:, :, 2] = 255; arr[:, :, 0] = 10
    assert np.allclose(nucleus_plane(Image.fromarray(arr)), 1.0)


def test_aspect_preserving_pad_and_resize():
    plane = np.ones((10, 20), np.float32)
    sq = pad_to_square(plane)
    assert sq.shape == (20, 20) and sq[:5].sum() == 0 and sq[5:15].min() == 1
    assert resize_plane(plane, 8).shape == (8, 8)


def test_real_jpeg_preprocess_shape():
    rows = [r for r in read_csv(MANIFEST) if r["model_eligible"] == "True"]
    p = preprocess(open_image(PROJECT_ROOT / "datasets" / rows[0]["relative_path"]), 512)
    assert p.shape == (512, 512) and 0 <= p.min() <= p.max() <= 1


# ------------------------------------------------------------------ duplicates
def test_duplicate_detection_hash_and_dihedral():
    rng = np.random.default_rng(1)
    a = rng.random((64, 64)).astype(np.float32)
    assert hamming(phash_plane(a), phash_plane(a.copy())) == 0
    assert max_dihedral_correlation(a, np.rot90(a)) > 0.999
    assert max_dihedral_correlation(a, np.fliplr(a)) > 0.999
    assert max_dihedral_correlation(a, rng.random((64, 64))) < 0.3


def test_manifest_records_known_h1_duplicates():
    rows = read_csv(MANIFEST)
    by_name = {(r["filename"], r["scope"]): r for r in rows}
    mip = by_name[("Nuc_H1_20X_1_MIP.jpg", "primary")]
    base = by_name[("Nuc_H1_20X_1.jpg", "primary")]
    assert mip["sha256"] == base["sha256"]
    assert mip["duplicate_role"] == "exact_duplicate_copy" and mip["parent_image_id"] == base["image_id"]
    assert mip["leakage_group"] == base["leakage_group"] and mip["model_eligible"] == "False"


def test_manifest_fields_and_counts():
    rows = read_csv(MANIFEST)
    primary = [r for r in rows if r["scope"] == "primary"]
    h1 = [r for r in primary if "/deekshaakka/" in r["relative_path"]]
    assert len(h1) == 25
    assert len({r["sha256"] for r in h1}) == 17
    for r in rows:
        assert len(r["sha256"]) == 64 and int(r["width"]) > 0 and r["leakage_group"]
        assert r["severity_label"] == ""  # no labels are ever inferred
    assert not any(r["relative_path"].lower().startswith("pamr") for r in rows)


def test_only_nucleus_sources_and_no_pamr():
    rows = read_csv(MANIFEST)
    for r in rows:
        assert r["relative_path"].startswith("Nucleus/") or "DeekshaNaik_H1_JPG/Nucleus/" in r["relative_path"]


# ------------------------------------------------------------------ labels never from filenames
def test_condition_never_from_filename():
    assert condition_for("Nucleus/deekshaakka/Nuc_c_40x_1.jpg")[0] == "H1 (undocumented)"
    assert condition_for("Nucleus/Control/40x/anything.jpg")[0] == "Control"
    assert condition_for("PAMR/Control/x.jpg")[0] == ""
    assert parse_magnification("Nuc_H1_63X_2a.jpg") == "63X" and parse_magnification("Nuc_c_40x_3.jpg") == "40X"


# ------------------------------------------------------------------ augmentation
def test_augmentation_reproducible_and_seed_dependent():
    rng = np.random.default_rng(2)
    plane = rng.random((64, 64)).astype(np.float32)
    v1 = generate_views(plane, "abc", "standard8", 42)
    v2 = generate_views(plane, "abc", "standard8", 42)
    v3 = generate_views(plane, "abc", "standard8", 7)
    assert len(v1) == 8
    for a, b in zip(v1, v2):
        assert np.array_equal(a[1], b[1]) and a[2] == b[2]
    assert any(not np.array_equal(a[1], c[1]) for a, c in zip(v1, v3))


def test_dihedral_views_are_exact_and_range_safe():
    rng = np.random.default_rng(3)
    plane = rng.random((32, 32)).astype(np.float32)
    rot = next(s for s in CATALOGUE if s.name == "rot90")
    assert np.allclose(apply_view(plane, rot, 0)[0], np.rot90(plane))
    for spec in CATALOGUE:
        out, _ = apply_view(plane, spec, view_seed(1, "x", spec.name))
        assert out.shape == plane.shape and out.min() >= 0 and out.max() <= 1


def test_augmentation_manifest_preserves_parents_and_is_training_only():
    aug = read_csv(AUG)
    rows = {r["image_id"]: r for r in read_csv(MANIFEST)}
    assert aug
    for a in aug:
        parent = rows[a["parent_image_id"]]
        assert a["parent_group_id"] == parent["leakage_group"]
        assert a["training_only"] == "True" and a["independent_sample"] == "False"
        assert (PROJECT_ROOT / "datasets" / a["generated_file"]).is_file()
        if a["label_kind"] == "unlabelled_preview":
            assert a["verified_class"] == "" and "unlabeled_preview" in a["generated_file"]
    # no unverified image may sit in the supervised severity folders
    assert not [a for a in aug if "/final_train/" in a["generated_file"] and a["label_kind"] != "verified_severity"]


# ------------------------------------------------------------------ splits / leakage
def _toy_dataset(n_per=6):
    rng = np.random.default_rng(4)
    classes = list(CONDITION_CLASSES)
    y = np.repeat(classes, n_per)
    groups = np.array([f"g{i // 2}" for i in range(len(y))])  # pairs share a group
    x = rng.normal(size=(len(y), 5)) + 3 * np.repeat(np.arange(4), n_per)[:, None]
    v = np.stack([x + rng.normal(scale=0.01, size=x.shape) for _ in range(3)], axis=1)
    return bm.Dataset(ids=[f"i{i}" for i in range(len(y))], y=y, groups=groups, magnification=np.array(["40X"] * len(y), dtype=object),
                      features={"f": x}, view_features={"standard8": {"f": v}}, classes=classes)


def test_split_isolation_groups_never_cross():
    ds = _toy_dataset()
    for _, _, tr, va in bm.outer_splits(ds, [1, 2]):
        assert not set(ds.groups[tr]) & set(ds.groups[va])


def test_no_augmentation_leakage_rows_come_only_from_training_indices():
    ds = _toy_dataset()
    tr = np.arange(0, 12)
    x, y = bm._rows(ds, "f", tr, "standard8")
    assert len(x) == len(tr) * 4
    expected = np.concatenate([ds.features["f"][tr], ds.view_features["standard8"]["f"][tr].reshape(-1, 5)])
    assert np.array_equal(x, expected)


def test_real_split_manifest_has_no_group_leakage():
    rows = read_csv(NUCLEUS_ROOT / "manifests" / "nucleus_split_manifest.csv")
    for seed in {r["repeat_seed"] for r in rows}:
        fold_of_group = {}
        for r in (x for x in rows if x["repeat_seed"] == seed):
            assert fold_of_group.setdefault(r["leakage_group"], r["outer_fold"]) == r["outer_fold"]


# ------------------------------------------------------------------ classes / missing class / probabilities
def test_four_class_mappings():
    assert SEVERITY_CLASSES == ("Control", "Mild", "Moderate", "Severe")
    assert CONDITION_CLASSES == ("Control", "Hypo", "Hypo+Met", "Met")


def test_missing_class_probability_alignment():
    p = bm._align(np.array([[0.2, 0.8]]), ["Hypo", "Met"], list(CONDITION_CLASSES))
    assert p.shape == (1, 4) and np.isclose(p.sum(), 1) and p[0, 0] == 0 and np.isclose(p[0, 3], 0.8)


def test_severity_gate_blocks_without_labels(tmp_path):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from nucleus_benchmark import severity_gate
    rows = [{"image_id": "a", "leakage_group": "g1"}, {"image_id": "b", "leakage_group": "g2"}]
    path = tmp_path / "labels.csv"
    path.write_text("image_id,severity_label,annotator,annotation_date\na,Mild,,\nb,Severe,dr x,2026-11-05\n", encoding="utf-8")
    labels, problems = severity_gate(rows, path)
    assert labels == {"b": "Severe"}  # unsigned label 'a' is not counted
    assert len(problems) == 4


def test_ordinal_model_and_metrics():
    rng = np.random.default_rng(5)
    y = np.repeat(list(SEVERITY_CLASSES), 10)
    x = np.repeat(np.arange(4.0), 10)[:, None] + rng.normal(scale=0.2, size=(40, 1))
    m = CumulativeOrdinalClassifier().fit(x, y)
    p = m.predict_proba(x)
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
    assert quadratic_weighted_kappa(y, y, SEVERITY_CLASSES) == pytest.approx(1.0)
    assert mean_absolute_ordinal_error(["Control"], ["Severe"], SEVERITY_CLASSES) == 3


def test_benchmark_metrics_contains_required_fields():
    ds = _toy_dataset()
    res = bm.evaluate_candidate(ds, "f", "logreg", "standard8", bm.outer_splits(ds, [1]), n_jobs=1)
    m = res["pooled_metrics_first_repeat"]
    for key in ("macro_f1", "balanced_accuracy", "mcc", "per_class", "confusion_matrix", "per_class_pr_auc"):
        assert key in m
    assert res["outer_macro_f1_mean"] > 0.5


# ------------------------------------------------------------------ export / inference / isolation
needs_export = pytest.mark.skipif(not (EXPORT / "model_manifest.json").is_file(), reason="run scripts/nucleus_export.py first")


@needs_export
def test_export_loads_and_predicts_normalised_probabilities():
    from cornea_ml.nucleus.predictor import NucleusPredictor
    pred = NucleusPredictor(EXPORT)
    samples = sorted((EXPORT / "sample_inputs").glob("*.jpg"))[:2]
    out = pred.predict_images(samples)
    assert len(out) == 2
    for o in out:
        assert set(o["probabilities"]) == set(CONDITION_CLASSES)
        assert sum(o["probabilities"].values()) == pytest.approx(1.0, abs=1e-6)
        assert o["predicted_class"] == max(o["probabilities"], key=o["probabilities"].get)


@needs_export
def test_export_matches_recorded_expected_predictions():
    import csv
    from cornea_ml.nucleus.predictor import NucleusPredictor
    pred = NucleusPredictor(EXPORT)
    rows = list(csv.DictReader((EXPORT / "sample_inputs" / "expected_predictions.csv").open(encoding="utf-8")))
    out = pred.predict_images([EXPORT / "sample_inputs" / r["input_file"] for r in rows])  # batch inference
    for r, o in zip(rows, out):
        assert o["predicted_class"] == r["predicted_class"]
        for c in CONDITION_CLASSES:
            assert o["probabilities"][c] == pytest.approx(float(r[f"probability_{c}"]), abs=1e-5)


@needs_export
def test_export_rejects_tampered_model_and_foreign_bundle(tmp_path):
    import shutil
    from cornea_ml.nucleus.predictor import BundleError, NucleusPredictor
    b = tmp_path / "b"
    shutil.copytree(EXPORT, b, ignore=shutil.ignore_patterns("checkpoint"))
    m = json.loads((b / "model_manifest.json").read_text())
    m["marker"] = "PAMR"
    (b / "model_manifest.json").write_text(json.dumps(m))
    with pytest.raises(BundleError):
        NucleusPredictor(b)
    m["marker"] = "Nucleus"; m["model_sha256"] = "0" * 64
    (b / "model_manifest.json").write_text(json.dumps(m))
    with pytest.raises(BundleError):
        NucleusPredictor(b)


def test_nucleus_package_never_imports_pamr_model_code():
    src = (PROJECT_ROOT / "src" / "cornea_ml" / "nucleus")
    text = "\n".join(p.read_text(encoding="utf-8") for p in src.glob("*.py"))
    for forbidden in ("selected_model.pkl", "GroupPredictor", "corneascope_bundle_predict", "cornea_embed_models", "import corneascope"):
        assert forbidden not in text
