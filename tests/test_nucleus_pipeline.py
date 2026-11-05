"""Tests for the HPC-ready Nucleus pipeline: shared task definition, fine-tuning (CE/CORAL/CORN), comparison integrity,
provenance, dataset validation, derived manifests and the fine-tuned export/predictor path.

Synthetic severity labels below exist ONLY inside pytest temporary folders to exercise code paths; they are never
written to the dataset and are not ground truth.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from cornea_ml.nucleus import NUCLEUS_ROOT, PROJECT_ROOT, SEVERITY_CLASSES
from cornea_ml.nucleus import finetune as ft
from cornea_ml.nucleus.inventory import read_csv
from cornea_ml.nucleus.tasks import TaskBlocked, _merge_groups, load_task, verified_labels

MAN = NUCLEUS_ROOT / "manifests"
TORCH_HOME = PROJECT_ROOT / "hpc_cache" / "torch"
torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")


def _synthetic_labels(tmp_path: Path, per_class_groups: int = 3, specimen: bool = False) -> Path:
    """Fake labels for code-path tests only (tmp dir; never the real annotation file)."""
    rows = read_csv(NUCLEUS_ROOT / "annotations" / "nucleus_labels.csv")
    pool = {r["image_id"] for r in load_task("condition").rows} | {r["image_id"] for r in rows}
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r["image_id"] in pool:
            groups.setdefault(r["leakage_group"], []).append(r)
    out = []
    for i, (g, members) in enumerate(sorted(groups.items())[: 4 * per_class_groups]):
        cls = SEVERITY_CLASSES[i % 4]
        for m in members:
            out.append({**m, "severity_label": cls, "annotator": "pytest-synthetic", "annotation_date": "2026-01-01",
                        "specimen_id": f"S{i // 2}" if specimen else ""})
    path = tmp_path / "labels.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(out)
    return path


# ------------------------------------------------------------------ task definition
def test_condition_task_matches_classical_benchmark_rows():
    task = load_task("condition")
    manifest = read_csv(MAN / "nucleus_image_manifest.csv")
    expected = [r["image_id"] for r in manifest if r["model_eligible"] == "True"]
    assert task.ids == expected
    assert list(task.groups) == [r["leakage_group"] for r in manifest if r["model_eligible"] == "True"]
    assert task.ordinal_order is None


def test_real_severity_task_is_blocked_without_expert_labels():
    with pytest.raises(TaskBlocked) as exc:
        load_task("severity")
    assert exc.value.verified == {} and len(exc.value.problems) == 4


def test_severity_task_loads_with_signed_labels_only(tmp_path):
    path = _synthetic_labels(tmp_path)
    task = load_task("severity", labels_path=path)
    assert task.classes == list(SEVERITY_CLASSES) and task.ordinal_order == tuple(SEVERITY_CLASSES)
    assert all(v >= 2 for v in task.group_counts().values())
    # an unsigned label is ignored
    rows = read_csv(path)
    rows[0]["annotator"] = ""
    assert rows[0]["image_id"] not in verified_labels(rows)


def test_specimen_groups_merge_with_leakage_groups(tmp_path):
    task = load_task("severity", labels_path=_synthetic_labels(tmp_path, specimen=True))
    leak = {r["image_id"]: r["leakage_group"] for r in task.rows}
    # two leakage groups sharing a specimen end up in one validation group, and no leakage group is split
    by_group: dict[str, set] = {}
    for i, g in zip(task.ids, task.groups):
        by_group.setdefault(g, set()).add(leak[i])
    assert any(len(v) > 1 for v in by_group.values())
    owner = {}
    for g, ls in by_group.items():
        for lg in ls:
            assert owner.setdefault(lg, g) == g
    assert "specimen_id" in task.notes[0]


def test_merge_groups_union_find():
    g = _merge_groups(np.array(["s1", "s1", "s2", "s3"]), np.array(["a", "b", "b", "c"]))
    assert g[0] == g[1] == g[2] and g[3] != g[0]


# ------------------------------------------------------------------ fine-tuning maths
@pytest.mark.parametrize("head", ["ce", "coral", "corn"])
def test_head_probabilities_are_normalised(head):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(7, 4 if head == "ce" else 3)) * 3
    p = ft.logits_to_proba(head, logits)
    assert p.shape == (7, 4) and np.allclose(p.sum(1), 1) and (p >= 0).all()


@pytest.mark.parametrize("head", ["ce", "coral", "corn"])
def test_losses_are_finite_and_decrease_toward_truth(head):
    y = torch.tensor([0, 1, 2, 3])
    w = torch.ones(4)
    k = 4 if head == "ce" else 3
    good = torch.full((4, k), -6.0)
    for i, t in enumerate(y.tolist()):
        if head == "ce":
            good[i, t] = 6.0
        else:
            good[i, :t] = 6.0  # P(y > j) high for j < t
    bad = -good
    lg, lb = ft.loss_fn(head, good, y, w), ft.loss_fn(head, bad, y, w)
    assert torch.isfinite(lg) and torch.isfinite(lb) and lg < lb


def test_coral_probabilities_follow_ordinal_cumulative_order():
    p = ft.logits_to_proba("coral", np.array([[5.0, 0.0, -5.0]]))
    assert p.argmax() == 1 or p.argmax() == 2


def test_class_weights_balance_and_ignore_absent_classes():
    w = ft.class_weights(np.array([0, 0, 0, 1]), 3)
    assert w[1] > w[0] and w[2] == 0


def test_inner_holdout_is_group_disjoint_and_inside_training():
    task = load_task("condition")
    y = np.array([task.classes.index(v) for v in task.y])
    tr = np.arange(0, len(y), 1)[: int(len(y) * 0.8)]
    fit_i, sel_i = ft.inner_holdout_split(y, task.groups, tr, 0.2, 42)
    assert set(fit_i) | set(sel_i) == set(tr)
    assert not set(task.groups[fit_i]) & set(task.groups[sel_i])


def test_ordinal_heads_rejected_for_nominal_task():
    with pytest.raises(ValueError):
        ft.FinetuneConfig(head="coral").validate(ordinal=False)
    ft.FinetuneConfig(head="corn").validate(ordinal=True)


@pytest.mark.parametrize("arch", ft.ARCHS)
@pytest.mark.parametrize("head", ["ce", "corn"])
def test_architectures_build_without_network(arch, head):
    net, prov = ft.NucleusNet.create(arch, head, 4, pretrained=False)
    net.eval()
    with torch.inference_mode():
        out = net(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 4 if head == "ce" else 3) and prov["pretrained"] is False


def test_offline_mode_refuses_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("CORNEA_OFFLINE", "1")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="stage_checkpoints"):
        ft.build_backbone("resnet18", pretrained=True)


# ------------------------------------------------------------------ fine-tuned bundle / predictor
def _torch_bundle(tmp: Path, task_id: str = "severity", classes=SEVERITY_CLASSES, marker: str = "Nucleus") -> Path:
    import hashlib
    import shutil
    b = tmp / "bundle"
    (b / "model").mkdir(parents=True)
    torch.manual_seed(0)
    net, _ = ft.NucleusNet.create("resnet18", "coral", 4, pretrained=False)
    cfg = {**ft.FinetuneConfig(arch="resnet18", head="coral", image_size=64).__dict__}
    torch.save({"state_dict": net.state_dict(), "config": cfg, "classes": list(SEVERITY_CLASSES), "task": task_id}, b / "model" / "model_final.pt")
    digest = hashlib.sha256((b / "model" / "model_final.pt").read_bytes()).hexdigest()
    (b / "model_manifest.json").write_text(json.dumps({"module": "nucleus", "marker": marker, "task_id": task_id, "task": task_id,
        "model_version": "test", "classes": list(classes), "model_kind": "torch_finetune", "feature_set": "finetune:resnet18",
        "model_file": "model/model_final.pt", "model_sha256": digest}), encoding="utf-8")
    shutil.copytree(PROJECT_ROOT / "src" / "cornea_ml", b / "code" / "cornea_nucleus", ignore=shutil.ignore_patterns("__pycache__"))
    return b


def test_torch_bundle_predicts_normalised_ordinal_probabilities(tmp_path):
    from cornea_ml.nucleus.predictor import NucleusPredictor
    b = _torch_bundle(tmp_path)
    img = next(iter(sorted((PROJECT_ROOT / "datasets" / "Nucleus" / "Control" / "40x").glob("*.jpg"))))
    out = NucleusPredictor(b).predict_images([img, img.read_bytes()], ["a.jpg", "b.jpg"])
    assert len(out) == 2 and set(out[0]["probabilities"]) == set(SEVERITY_CLASSES)
    for o in out:
        assert abs(sum(o["probabilities"].values()) - 1) < 1e-6 and o["predicted_class"] in SEVERITY_CLASSES
    assert out[0]["probabilities"] == pytest.approx(out[1]["probabilities"])  # path and bytes give identical results


def test_torch_bundle_rejects_tampering_foreign_marker_and_bad_class_order(tmp_path):
    from cornea_ml.nucleus.predictor import BundleError, NucleusPredictor
    b = _torch_bundle(tmp_path / "a")
    with (b / "model" / "model_final.pt").open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(BundleError, match="SHA-256"):
        NucleusPredictor(b)
    with pytest.raises(BundleError, match="Nucleus"):
        NucleusPredictor(_torch_bundle(tmp_path / "b", marker="PAMR"))
    with pytest.raises(BundleError, match="ordered"):
        NucleusPredictor(_torch_bundle(tmp_path / "c", classes=("Mild", "Control", "Moderate", "Severe")))


# ------------------------------------------------------------------ comparison integrity
def _fake_run(d: Path, task: str, folds, manifest_sha="m", labels_sha="l", f1=0.5, arch="resnet18", head="ce", complete=True):
    d.mkdir(parents=True)
    with (d / "fold_assignments.csv").open("w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["image_id", "repeat_seed", "outer_fold"]); w.writerows(folds)
    (d / "run_provenance.json").write_text(json.dumps({"task": task, "dataset": {"image_manifest_sha256": manifest_sha, "labels_sha256": labels_sha}}))
    pooled = {"per_class": {}, "mcc": 0.1, "quadratic_weighted_kappa": None, "mean_absolute_ordinal_error": None}
    (d / "summary.json").write_text(json.dumps({"outer_macro_f1_mean": f1, "outer_macro_f1_sd": 0.1, "outer_balanced_accuracy_mean": f1,
        "pooled_metrics_first_repeat": pooled, "feature_set": f"finetune:{arch}", "model": f"finetune_{head}",
        "policy": "online_augmentation", "config": {"arch": arch, "head": head}}))
    if complete:
        (d / "COMPLETE").write_text("x")
    return d


def test_compare_refuses_mismatched_folds_checksums_and_incomplete_runs(tmp_path):
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from nucleus_compare import check_runs, collect, select
    folds = [("a", "42", "0"), ("b", "42", "1")]
    r1 = _fake_run(tmp_path / "r1", "severity", folds, f1=0.60)
    r2 = _fake_run(tmp_path / "r2", "severity", folds, f1=0.605, arch="convnext_tiny")
    assert check_runs("severity", [r1, r2]) == []
    best = select(collect(None, [r1, r2]))
    assert best["candidate"] == "finetune:resnet18/ce"  # within the tie margin -> simpler architecture wins
    r3 = _fake_run(tmp_path / "r3", "severity", [("a", "42", "1"), ("b", "42", "0")])
    r4 = _fake_run(tmp_path / "r4", "severity", folds, labels_sha="other")
    r5 = _fake_run(tmp_path / "r5", "severity", folds, complete=False)
    r6 = _fake_run(tmp_path / "r6", "condition", folds)
    problems = check_runs("severity", [r1, r3, r4, r5, r6])
    assert len(problems) == 4 and any("folds differ" in p for p in problems) and any("checksums" in p for p in problems)
    assert any("COMPLETE" in p for p in problems) and any("task" in p for p in problems)


# ------------------------------------------------------------------ provenance / validation / manifests / config
def test_provenance_records_commit_checksums_versions_and_gpu():
    from cornea_ml.nucleus.provenance import collect
    p = collect(seeds=[42], config={"x": 1})
    assert p["dataset"]["image_manifest_sha256"] and len(p["dataset"]["image_manifest_sha256"]) == 64
    assert p["git"]["source"] in ("git", "bundle GIT_COMMIT file", "unavailable")
    assert p["software"]["torch"] and "cuda_available" in p["gpu"] and p["seeds"] == [42]


@pytest.mark.parametrize("task,code", [("severity", 2), ("condition", 0)])
def test_dataset_validation_exit_codes(tmp_path, task, code):
    out = tmp_path / "v.json"
    proc = subprocess.run([sys.executable, str(PROJECT_ROOT / "hpc/nucleus/scripts/validate_dataset.py"), "--task", task, "--out", str(out)],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == code, proc.stdout + proc.stderr
    rep = json.loads(out.read_text())
    assert rep["manifest"]["missing"] == [] and rep["manifest"]["sha256_mismatch"] == []
    if task == "condition":
        assert rep["task_status"]["fold_group_leaks"] == 0


def test_group_manifest_covers_every_primary_file_once():
    groups = read_csv(MAN / "nucleus_group_manifest.csv")
    primary = [r for r in read_csv(MAN / "nucleus_image_manifest.csv") if r["scope"] == "primary"]
    names = [f for g in groups for f in g["filenames"].split(";")]
    assert len(names) == len(primary) and sum(int(g["n_files"]) for g in groups) == len(primary)


def test_label_manifest_reports_zero_verified_labels():
    rows = read_csv(MAN / "nucleus_label_manifest.csv")
    assert rows and all(r["label_status"] == "unlabelled" for r in rows)
    assert all(r["label_source"] == "none" for r in rows)


def test_fold_augmentation_index_never_contains_validation_parents():
    split = read_csv(MAN / "nucleus_split_manifest.csv")
    groups: dict[tuple[str, str], set[str]] = {}
    for s in split:
        groups.setdefault((s["repeat_seed"], s["outer_fold"]), set()).add(s["leakage_group"])
    idx = read_csv(MAN / "nucleus_fold_augmentation_index.csv")
    assert idx
    for r in idx:
        assert r["parent_group_id"] not in groups[(r["repeat_seed"], r["outer_fold"])]
    assert len(groups) == 15  # 3 repeats x 5 folds


def test_hpc_config_reader_and_task_override(monkeypatch):
    script = PROJECT_ROOT / "hpc/nucleus/scripts/cfg.py"
    get = lambda key, env=None: subprocess.run([sys.executable, str(script), key], capture_output=True, text=True,  # noqa: E731
                                                env={**__import__("os").environ, **(env or {})}).stdout.strip()
    assert get("task") in ("severity", "condition")
    assert get("task", {"CORNEA_TASK": "condition"}) == "condition"
    assert get("seeds") == "42 43 44"
    assert set(get("finetune.archs").split()) <= set(ft.ARCHS)


def test_shell_and_slurm_scripts_use_lf_line_endings():
    files = list((PROJECT_ROOT / "hpc" / "nucleus").rglob("*.sh")) + list((PROJECT_ROOT / "hpc" / "nucleus").rglob("*.slurm"))
    assert len(files) >= 15
    for f in files:
        assert b"\r\n" not in f.read_bytes(), f
