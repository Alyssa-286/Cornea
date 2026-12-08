"""Single definition of the rows, labels and groups used by every Nucleus training entry point.

The classical benchmark (scripts/nucleus_benchmark.py), the fine-tuning benchmark (scripts/nucleus_finetune.py)
and the HPC stage scripts all call :func:`load_task`, so they see the same samples in the same order and
therefore the same StratifiedGroupKFold splits for a given seed.

Severity labels come only from expert rows in ``annotations/nucleus_labels.csv`` that carry a class, an
annotator and a date. Nothing is ever derived from filenames, folders, magnification or model output.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import CONDITION_CLASSES, NUCLEUS_ROOT, SEVERITY_CLASSES
from .inventory import read_csv

MANIFEST = NUCLEUS_ROOT / "manifests" / "nucleus_image_manifest.csv"
LABELS = NUCLEUS_ROOT / "annotations" / "nucleus_labels.csv"
MIN_GROUPS_PER_CLASS = 2
RECOMMENDED_GROUPS_PER_CLASS = 5


class TaskBlocked(RuntimeError):
    def __init__(self, problems: list[str], verified: dict[str, str], eligible: int):
        super().__init__("; ".join(problems))
        self.problems, self.verified, self.eligible = problems, verified, eligible


@dataclass
class Task:
    name: str
    rows: list[dict[str, str]]
    y: np.ndarray
    groups: np.ndarray
    classes: list[str]
    ordinal_order: tuple[str, ...] | None
    notes: list[str] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        return [r["image_id"] for r in self.rows]

    def class_counts(self) -> dict[str, int]:
        return dict(Counter(self.y.tolist()))

    def group_counts(self) -> dict[str, int]:
        return {c: len({g for g, v in zip(self.groups, self.y) if v == c}) for c in self.classes}


def verified_labels(label_rows: list[dict[str, str]]) -> dict[str, str]:
    """A label counts only if it is one of the four classes AND names an annotator and a date."""
    out = {}
    for r in label_rows:
        lab = (r.get("severity_label") or "").strip()
        if lab in SEVERITY_CLASSES and (r.get("annotator") or "").strip() and (r.get("annotation_date") or "").strip():
            out[r["image_id"]] = lab
    return out


def severity_pool(manifest: list[dict[str, str]]) -> list[dict[str, str]]:
    return [r for r in manifest if r["scope"] == "primary" and r["duplicate_role"] == "representative" and r["standard_export"] == "True"]


def severity_problems(pool: list[dict[str, str]], labels: dict[str, str]) -> list[str]:
    by_id = {r["image_id"]: r for r in pool}
    problems = []
    for c in SEVERITY_CLASSES:
        groups = {by_id[i]["leakage_group"] for i, v in labels.items() if v == c and i in by_id}
        if len(groups) < MIN_GROUPS_PER_CLASS:
            problems.append(f"class {c}: {len(groups)} independent (duplicate-separated) groups; at least "
                            f"{MIN_GROUPS_PER_CLASS} required ({RECOMMENDED_GROUPS_PER_CLASS}+ recommended)")
    return problems


def specimen_or_leakage_group(row: dict[str, str], label_row: dict[str, str] | None) -> str:
    """Group by cornea when an expert recorded it (strictest), otherwise by leakage group."""
    spec = ((label_row or {}).get("specimen_id") or row.get("specimen_id") or "").strip()
    return f"specimen:{spec}" if spec else row["leakage_group"]


def load_task(task: str, manifest_path: Path = MANIFEST, labels_path: Path = LABELS) -> Task:
    manifest = read_csv(manifest_path)
    if task == "severity":
        pool = severity_pool(manifest)
        label_rows = read_csv(labels_path) if labels_path.is_file() else []
        by_label = {r["image_id"]: r for r in label_rows}
        labels = {k: v for k, v in verified_labels(label_rows).items() if k in {r["image_id"] for r in pool}}
        problems = severity_problems(pool, labels)
        if problems:
            raise TaskBlocked(problems, labels, len(pool))
        rows = [r for r in pool if r["image_id"] in labels]
        groups = np.array([specimen_or_leakage_group(r, by_label.get(r["image_id"])) for r in rows])
        # a specimen group must never split a leakage group: merge both relations (union-find)
        groups = _merge_groups(groups, np.array([r["leakage_group"] for r in rows]))
        notes = []
        if any(g.startswith("specimen:") for g in groups):
            notes.append("validation groups use expert specimen_id where recorded")
        else:
            notes.append("no specimen_id recorded: validation groups are duplicate/near-duplicate families, not corneas")
        return Task("severity", rows, np.array([labels[r["image_id"]] for r in rows]), groups,
                    list(SEVERITY_CLASSES), tuple(SEVERITY_CLASSES), notes)
    if task == "condition":
        rows = [r for r in manifest if r["model_eligible"] == "True"]
        return Task("condition", rows, np.array([r["condition"] for r in rows]), np.array([r["leakage_group"] for r in rows]),
                    list(CONDITION_CLASSES), None,
                    ["exploratory experimental-condition pilot; NOT severity"])
    raise ValueError(f"unknown task {task!r}")


def _merge_groups(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for x, y in zip(a, b):
        ra, rb = find("a:" + x), find("b:" + y)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = [find("a:" + x) for x in a]
    names = {r: f"grp{i:03d}:{r.split(':', 1)[1]}" for i, r in enumerate(sorted(set(roots)))}
    return np.array([names[r] for r in roots])
