"""Merge the classical benchmark and the fine-tuning runs into one leakage-safe model comparison and select the winner.

    python scripts/nucleus_compare.py --task severity --classical <classical run dir> --finetune <ft run dir> [<ft run dir> ...] \
        --out <dir>

Integrity checks before anything is compared (a failure exits 1 and selects nothing):
  * every run is COMPLETE and for the same task;
  * every run used the same image-manifest and label-file SHA-256 (run_provenance.json);
  * every run used identical outer folds: the same (image_id, repeat_seed, outer_fold) triples.
Selection: highest mean outer-fold macro-F1; candidates within TIE_MARGIN are resolved by the pre-declared complexity
order (classical simpler than fine-tuned CNNs). Balanced accuracy, per-class recall and, for severity, QWK / ordinal
MAE are reported next to it. The independent test set is never used here.
Writes: model_comparison_all.csv/.json, selection.json, comparison.md.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus.benchmark import COMPLEXITY, FEATURE_COMPLEXITY, TIE_MARGIN  # noqa: E402

FT_COMPLEXITY = {"mobilenet_v3_large": 6, "efficientnet_b0": 6, "resnet18": 6, "convnext_tiny": 7}
BASELINES = {"majority", "magnification_only"}


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _folds(run: Path) -> set[tuple[str, str, str]]:
    with (run / "fold_assignments.csv").open(encoding="utf-8") as fh:
        return {(r["image_id"], r["repeat_seed"], r["outer_fold"]) for r in csv.DictReader(fh)}


def _prov(run: Path) -> dict:
    p = run / "run_provenance.json"
    return _json(p) if p.is_file() else {}


def check_runs(task: str, runs: list[Path]) -> list[str]:
    problems, ref_folds, ref_data = [], None, None
    for run in runs:
        if not (run / "COMPLETE").is_file():
            problems.append(f"{run.name}: not COMPLETE (failed or still running)")
            continue
        prov = _prov(run)
        if not prov:
            problems.append(f"{run.name}: run_provenance.json missing")
            continue
        run_task = prov.get("task") or prov.get("config", {}).get("task")
        if run_task != task:
            problems.append(f"{run.name}: task {run_task!r} != {task!r}")
        data = (prov["dataset"]["image_manifest_sha256"], prov["dataset"]["labels_sha256"])
        ref_data = ref_data or data
        if data != ref_data:
            problems.append(f"{run.name}: dataset/label checksums differ from the first run")
        folds = _folds(run)
        ref_folds = ref_folds if ref_folds is not None else folds
        if folds != ref_folds:
            problems.append(f"{run.name}: outer folds differ from the first run (not comparable)")
    return problems


def collect(classical: Path | None, finetune: list[Path]) -> list[dict]:
    rows = []
    if classical:
        metrics = _json(classical / "metrics.json")
        sel = metrics["selected"]
        for r in _json(classical / "model_comparison.json"):
            is_sel = r["feature_set"] == sel["feature_set"] and r["model"] == sel["model"] and r["policy"] == "standard8"
            pooled = metrics["cross_validation"]["pooled_oof_first_repeat"] if is_sel else {}
            rows.append({"family": "baseline" if r["model"] in BASELINES else "classical", "run": classical.name,
                         "candidate": f"{r['feature_set']}/{r['model']}", "feature_set": r["feature_set"], "model": r["model"],
                         "policy": r["policy"], "outer_macro_f1_mean": r["outer_macro_f1_mean"], "outer_macro_f1_sd": r["outer_macro_f1_sd"],
                         "outer_balanced_accuracy_mean": r["outer_balanced_accuracy_mean"],
                         "pooled_mcc_mean": r.get("pooled_oof_mcc_mean_over_repeats"),
                         "qwk": pooled.get("quadratic_weighted_kappa"), "ordinal_mae": pooled.get("mean_absolute_ordinal_error"),
                         "complexity": COMPLEXITY.get(r["model"], 5) + FEATURE_COMPLEXITY.get(r["feature_set"], 3),
                         "per_class_recall": {c: v["recall"] for c, v in pooled.get("per_class", {}).items()}})
    for run in finetune:
        s = _json(run / "summary.json")
        pooled = s["pooled_metrics_first_repeat"]
        arch = s["config"]["arch"]
        rows.append({"family": "deep_learning", "run": run.name, "candidate": f"finetune:{arch}/{s['config']['head']}",
                     "feature_set": s["feature_set"], "model": s["model"], "policy": s["policy"],
                     "outer_macro_f1_mean": s["outer_macro_f1_mean"], "outer_macro_f1_sd": s["outer_macro_f1_sd"],
                     "outer_balanced_accuracy_mean": s["outer_balanced_accuracy_mean"], "pooled_mcc_mean": pooled.get("mcc"),
                     "qwk": pooled.get("quadratic_weighted_kappa"), "ordinal_mae": pooled.get("mean_absolute_ordinal_error"),
                     "complexity": FT_COMPLEXITY.get(arch, 7) + (0 if s["config"]["head"] == "ce" else 1),
                     "per_class_recall": {c: v["recall"] for c, v in pooled.get("per_class", {}).items()}})
    return rows


def select(rows: list[dict]) -> dict:
    eligible = [r for r in rows if r["family"] != "baseline" and r["policy"] in ("standard8", "online_augmentation")]
    top = max(r["outer_macro_f1_mean"] for r in eligible)
    tied = sorted([r for r in eligible if r["outer_macro_f1_mean"] >= top - TIE_MARGIN],
                  key=lambda r: (r["complexity"], -r["outer_macro_f1_mean"]))
    best = dict(tied[0])
    base = {r["model"]: r["outer_macro_f1_mean"] for r in rows if r["family"] == "baseline"}
    best["selection_rule"] = (f"highest mean outer-fold macro-F1 ({top:.3f}); {len(tied)} candidate(s) within {TIE_MARGIN} resolved "
                              "by pre-declared complexity (simpler preferred)")
    best["tied_candidates"] = [f"{r['candidate']} ({r['outer_macro_f1_mean']:.3f})" for r in tied]
    best["baselines"] = base
    best["beats_baselines"] = all(best["outer_macro_f1_mean"] > v for v in base.values()) if base else None
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["severity", "condition"], required=True)
    ap.add_argument("--classical", default=None)
    ap.add_argument("--finetune", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-partial", action="store_true", help="skip incomplete fine-tuning runs instead of failing")
    args = ap.parse_args()
    classical = Path(args.classical).resolve() if args.classical else None
    ft = [Path(p).resolve() for p in args.finetune]
    if args.allow_partial:
        skipped = [p for p in ft if not (p / "COMPLETE").is_file()]
        ft = [p for p in ft if p not in skipped]
        for p in skipped:
            print(f"skipping incomplete run {p.name}")
    runs = ([classical] if classical else []) + ft
    if not runs:
        print("nothing to compare"); return 1
    problems = check_runs(args.task, runs)
    if problems:
        print("COMPARISON REFUSED:\n  " + "\n  ".join(problems)); return 1
    rows = collect(classical, ft)
    best = select(rows)
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    rows.sort(key=lambda r: -r["outer_macro_f1_mean"])
    fields = ["family", "candidate", "policy", "outer_macro_f1_mean", "outer_macro_f1_sd", "outer_balanced_accuracy_mean",
              "pooled_mcc_mean", "qwk", "ordinal_mae", "complexity", "run"]
    with (out / "model_comparison_all.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    (out / "model_comparison_all.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out / "selection.json").write_text(json.dumps({"task": args.task, "selected": best, "runs": [str(r) for r in runs]}, indent=2), encoding="utf-8")
    md = [f"# Nucleus model comparison ({args.task})", "", f"Selected: **{best['candidate']}** ({best['family']}) - {best['selection_rule']}.", "",
          "| family | candidate | macro-F1 (mean ± sd) | balanced acc | MCC | QWK | ordinal MAE |", "|---|---|---|---|---|---|---|"]
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for r in rows:
        md.append(f"| {r['family']} | {r['candidate']} | {r['outer_macro_f1_mean']:.3f} ± {r['outer_macro_f1_sd']:.3f} | "
                  f"{f(r['outer_balanced_accuracy_mean'])} | {f(r['pooled_mcc_mean'])} | {f(r['qwk'])} | {f(r['ordinal_mae'])} |")
    (out / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"selected {best['candidate']} macro-F1 {best['outer_macro_f1_mean']:.3f}; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
