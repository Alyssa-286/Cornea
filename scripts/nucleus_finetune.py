"""Fine-tuning benchmark (transfer learning) for Nucleus: CV evaluation and/or the final fit of one architecture/head.

Usage (project root)
    # leakage-safe CV (3 repeats x 5 group folds), resumable:
    python scripts/nucleus_finetune.py --task severity --arch resnet18 --head ce --output-root runs_hpc
    # CPU pipeline smoke test (tiny subset, 1 repeat x 2 folds, 2 epochs, NOT a performance estimate):
    python scripts/nucleus_finetune.py --task condition --arch resnet18 --smoke --output-root runs
    # final fit on all labelled originals with the median CV best epoch:
    python scripts/nucleus_finetune.py --task severity --arch resnet18 --head ce --final --from-cv <cv run dir>

Every run directory contains run_provenance.json, config.json, fold_assignments.csv, folds/*.json (atomic per fold),
oof_predictions.csv, summary.json (same schema as the classical benchmark) and a log. Exit codes: 0 ok, 2 blocked
(severity labels insufficient; blocker JSON written), 1 error.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.nucleus import DATASETS, NUCLEUS_ROOT  # noqa: E402
from cornea_ml.nucleus import benchmark as bm  # noqa: E402
from cornea_ml.nucleus import finetune as ft  # noqa: E402
from cornea_ml.nucleus import provenance  # noqa: E402
from cornea_ml.nucleus.tasks import TaskBlocked, load_task  # noqa: E402

SEEDS = [42, 43, 44]


class _Log:
    def __init__(self, path: Path):
        self.fh = path.open("a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.fh.write(line + "\n"); self.fh.flush()


def write_blocker(task_name: str, exc: TaskBlocked, out_root: Path) -> None:
    from collections import Counter
    path = out_root / f"nucleus_{task_name}_finetune_BLOCKED.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task": task_name, "status": "blocked", "problems": exc.problems,
                                "verified_labels": len(exc.verified), "verified_by_class": dict(Counter(exc.verified.values())),
                                "eligible_unique_images": exc.eligible,
                                "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=2), encoding="utf-8")
    print(f"BLOCKED: {'; '.join(exc.problems)}\nwrote {path}", flush=True)


def smoke_subset(task, per_class: int = 4):
    """Small, class-balanced subset of whole groups for the CPU smoke test."""
    keep = []
    for c in task.classes:
        idx = [i for i, v in enumerate(task.y) if v == c]
        seen, chosen = set(), []
        for i in idx:
            if task.groups[i] not in seen and len(seen) < per_class:
                seen.add(task.groups[i])
            if task.groups[i] in seen:
                chosen.append(i)
        keep += chosen
    keep = sorted(keep)
    task.rows = [task.rows[i] for i in keep]
    task.y, task.groups = task.y[keep], task.groups[keep]
    return task


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["severity", "condition"], required=True)
    ap.add_argument("--arch", choices=ft.ARCHS, default="resnet18")
    ap.add_argument("--head", choices=ft.HEADS, default="ce")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--output-root", default=str(ROOT / "runs"))
    ap.add_argument("--run-name", default=None, help="fixed run directory name (enables resume across Slurm requeues)")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU pipeline test: 4 groups/class, 1 repeat x 2 folds, 2 epochs, 128 px")
    ap.add_argument("--final", action="store_true", help="fit on all labelled originals (no CV); needs --from-cv")
    ap.add_argument("--from-cv", default=None, help="CV run directory whose median best epoch sets the final epoch count")
    args = ap.parse_args()

    out_root = Path(args.output_root).resolve()
    try:
        task = load_task(args.task)
    except TaskBlocked as exc:
        write_blocker(args.task, exc, out_root)
        return 2

    cfg = ft.FinetuneConfig(arch=args.arch, head=args.head)
    if args.smoke:
        task = smoke_subset(task)
        cfg.epochs, cfg.image_size, cfg.batch_size, cfg.warmup_frozen_epochs, cfg.patience = 2, 128, 8, 1, 2
        args.seeds, args.folds = args.seeds[:1], 2
    for name in ("epochs", "batch_size", "image_size"):
        if getattr(args, name) is not None:
            setattr(cfg, name, getattr(args, name))
    try:
        cfg.validate(ordinal=task.ordinal_order is not None)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    mode = "final" if args.final else ("smoke" if args.smoke else "cv")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / (args.run_name or f"nucleus_{task.name}_ft_{cfg.key()}_{mode}_{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)
    log = _Log(run_dir / "run.log")
    log(f"task {task.name} | {len(task.rows)} originals | classes {task.class_counts()} | groups/class {task.group_counts()}")
    log(f"config {json.dumps(asdict(cfg))}")
    provenance.write(run_dir / "run_provenance.json", seeds=args.seeds, config={**asdict(cfg), "mode": mode, "folds": args.folds},
                     extra={"task": task.name, "task_notes": task.notes, "n_originals": len(task.rows)})
    (run_dir / "config.json").write_text(json.dumps({**asdict(cfg), "task": task.name, "classes": task.classes, "mode": mode,
                                                     "seeds": args.seeds, "folds": args.folds}, indent=2), encoding="utf-8")
    t0 = time.perf_counter()
    planes = ft.load_planes(task.rows, DATASETS)
    log(f"loaded {len(planes)} DAPI planes in {time.perf_counter() - t0:.1f}s; device {ft.resolve_device(cfg.device)}")

    if args.final:
        if not args.from_cv:
            log("--final needs --from-cv <cv run dir>"); return 1
        summary = json.loads((Path(args.from_cv) / "summary.json").read_text(encoding="utf-8"))
        epochs = int(np.median(summary["best_epochs"]))
        y_idx = np.array([task.classes.index(v) for v in task.y])
        model, info = ft.train_one(planes, y_idx, np.arange(len(task.y)), None, len(task.classes), cfg,
                                   ft.resolve_device(cfg.device), max_epochs=max(epochs, 1), log=log)
        import torch
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "config": asdict(cfg),
                    "classes": task.classes, "task": task.name, "epochs": epochs,
                    "weights_provenance": info["weights_provenance"]}, run_dir / "model_final.pt")
        (run_dir / "final_training.json").write_text(json.dumps({"epochs": epochs, "from_cv": str(args.from_cv), "history": info["history"],
                                                                 "n_train": len(task.y), "class_counts": task.class_counts()}, indent=2), encoding="utf-8")
        log(f"final model written: {run_dir / 'model_final.pt'}")
        return 0

    ds_stub = bm.Dataset(ids=task.ids, y=task.y, groups=task.groups, magnification=np.array([]), features={}, view_features={},
                         classes=task.classes)
    splits = bm.outer_splits(ds_stub, args.seeds, n_splits=args.folds)
    with (run_dir / "fold_assignments.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "group", "label", "repeat_seed", "outer_fold", "role"])
        for s, k, tr, va in splits:
            for i in va:
                w.writerow([task.ids[i], task.groups[i], task.y[i], s, k, "validation (original, never augmented)"])
    results = ft.run_cv(planes, task.y, task.groups, task.classes, splits, cfg, run_dir, log=log)
    summary, oof = ft.summarise(results, task.y, task.classes, task.ordinal_order, task.ids)
    summary.update({"feature_set": f"finetune:{cfg.arch}", "model": f"finetune_{cfg.head}", "policy": "online_augmentation",
                    "family": "deep_learning", "task": task.name, "mode": mode, "config": asdict(cfg),
                    "seconds": round(time.perf_counter() - t0, 1), "classes": task.classes})
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    with (run_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(oof[0]))
        w.writeheader(); w.writerows(oof)
    (run_dir / "COMPLETE").write_text(stamp, encoding="utf-8")
    log(f"{mode} done: macro-F1 {summary['outer_macro_f1_mean']:.3f} +- {summary['outer_macro_f1_sd']:.3f} | "
        f"balanced acc {summary['outer_balanced_accuracy_mean']:.3f} | {summary['seconds']}s")
    if args.smoke:
        log("SMOKE TEST ONLY: tiny subset, 2 epochs, 128 px. These numbers are not a performance estimate.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
