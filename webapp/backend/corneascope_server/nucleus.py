"""Nucleus (DAPI) module for CorneaScope: dataset, audit, augmentation, preprocessing, results, inference, annotation.

Isolation rules
  * Loads ONLY the exported Nucleus bundle (exports/nucleus_final_export). Its code is imported as the
    separate package ``cornea_nucleus`` so it can never shadow the PAMR bundle's ``cornea_ml``.
  * Never calls, or falls back to, the PAMR h7/hm7/m7 model.
  * The bundle declares its task in model_manifest.json. A condition-pilot bundle predicts experimental
    condition (Control / Hypo / Hypo+Met / Met) and four-class severity stays gated (HTTP 409). Severity is
    served only by a bundle whose manifest says task_id == "severity" with the ordered classes
    Control < Mild < Moderate < Severe (produced by the HPC pipeline from expert labels).
  * Never writes to datasets/; annotation exports go to webapp/data/exports/.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import secrets
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import AppConfig
from .db import Database, utcnow

log = logging.getLogger("corneascope.nucleus")
SEVERITY_CLASSES = ("Control", "Mild", "Moderate", "Severe")
SUPPORTED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
MIN_GROUPS_PER_CLASS = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS nucleus_predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT NOT NULL, input_name TEXT NOT NULL, sha256 TEXT NOT NULL,
  predicted_class TEXT NOT NULL, probabilities TEXT NOT NULL, confidence REAL NOT NULL, uncertainty TEXT NOT NULL,
  warnings TEXT NOT NULL DEFAULT '', model_version TEXT NOT NULL, task TEXT NOT NULL, actor TEXT NOT NULL, created_utc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nucleus_annotations (
  id INTEGER PRIMARY KEY AUTOINCREMENT, image_id TEXT NOT NULL UNIQUE, severity_label TEXT NOT NULL
    CHECK (severity_label IN ('Control','Mild','Moderate','Severe')),
  confidence TEXT NOT NULL DEFAULT '', specimen_id TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
  annotator TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1, created_utc TEXT NOT NULL, updated_utc TEXT NOT NULL);
"""


class NucleusError(ValueError):
    pass


class NucleusUnavailable(RuntimeError):
    pass


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


class NucleusService:
    def __init__(self, config: AppConfig, db: Database):
        self.config = config
        root = config.project_root
        self.datasets = root / "datasets"
        self.nroot = self.datasets / "Nucleus"
        self.bundle_dir = getattr(config, "nucleus_bundle_override", None) or (root / "exports" / "nucleus_final_export")
        self.report_md = root / "reports" / "NUCLEUS_DEMO_REPORT.md"
        self.state, self.error, self.load_seconds = "not_loaded", "", None
        self._predictor = None
        self._lock, self._plock = threading.Lock(), threading.Lock()
        with db.tx() as conn:
            conn.executescript(SCHEMA)
        self._manifest: list[dict[str, str]] | None = None

    # ------------------------------------------------------------------ data
    def manifest(self) -> list[dict[str, str]]:
        if self._manifest is None:
            self._manifest = _read_csv(self.nroot / "manifests" / "nucleus_image_manifest.csv")
        return self._manifest

    def _by_id(self) -> dict[str, dict[str, str]]:
        return {r["image_id"]: r for r in self.manifest()}

    def overview(self, db: Database) -> dict[str, Any]:
        summary = _read_json(self.nroot / "reports" / "nucleus_dataset_summary.json") or {}
        aug = _read_json(self.nroot / "reports" / "nucleus_augmentation_summary.json") or {}
        blocker = _read_json(self.nroot / "reports" / "nucleus_severity_training_blocker.json")
        return {"available": bool(self.manifest()), "summary": summary, "augmentation": aug,
                "severity_blocker": blocker, "severity_readiness": self.readiness(db), "model": self.status(),
                "pamr_isolation": "PAMR is a separate module (see the PAMR pilot pages). No PAMR image, feature or model is used here."}

    def images(self, scope: str = "primary", condition: str = "", q: str = "") -> list[dict[str, Any]]:
        out = []
        for r in self.manifest():
            if scope and scope != "all" and r["scope"] != scope:
                continue
            if condition and r["condition"] != condition:
                continue
            if q and q.lower() not in r["relative_path"].lower():
                continue
            out.append({k: r[k] for k in ("image_id", "filename", "relative_path", "scope", "condition", "condition_detail", "magnification",
                                          "is_mip", "width", "height", "format", "mode", "file_size_bytes", "sha256", "duplicate_role",
                                          "parent_image_id", "relation", "exact_duplicate_group", "near_duplicate_group", "leakage_group",
                                          "acquisition_group", "model_eligible", "exclusion_reason", "quality_issues", "source_file")})
        return out

    def duplicate_pairs(self) -> list[dict[str, str]]:
        return _read_csv(self.nroot / "manifests" / "nucleus_duplicate_audit.csv")

    def _resolve_dataset_file(self, relative: str) -> Path:
        path = (self.datasets / relative).resolve()
        if self.datasets.resolve() not in path.parents or path.suffix.lower() not in SUPPORTED or not path.is_file():
            raise NucleusError("Unknown image")
        return path

    def _thumb(self, src: Path, key: str, size: int) -> Path:
        size = max(64, min(int(size), 1024))
        out = self.config.thumbs_dir / "nucleus" / f"{key}_{size}.jpg"
        if not out.exists():
            with Image.open(src) as im:
                im.seek(0)
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            plane = rgb[:, :, 2]
            lo, hi = np.percentile(plane, [1, 99.5])
            disp = np.clip((plane - lo) / max(hi - lo, 1e-6), 0, 1)
            b = np.uint8(disp * 255)
            img = Image.fromarray(np.stack([b // 6, b // 2, b], axis=2))  # blue-cyan LUT for visibility (display only)
            img.thumbnail((size, size), Image.Resampling.BOX)
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out, quality=88)
        return out

    def image_thumb(self, image_id: str, size: int = 320) -> Path:
        row = self._by_id().get(image_id)
        if not row:
            raise NucleusError("Unknown image")
        return self._thumb(self._resolve_dataset_file(row["relative_path"]), image_id, size)

    def image_original(self, image_id: str) -> Path:
        row = self._by_id().get(image_id)
        if not row:
            raise NucleusError("Unknown image")
        return self._resolve_dataset_file(row["relative_path"])

    # ------------------------------------------------------------------ augmentation
    def augmentation(self) -> dict[str, Any]:
        rows = _read_csv(self.nroot / "manifests" / "nucleus_augmentation_manifest.csv")
        by_parent: dict[str, dict[str, Any]] = {}
        for i, r in enumerate(rows):
            p = by_parent.setdefault(r["parent_image_id"], {"parent_image_id": r["parent_image_id"], "parent_filename": r["parent_filename"],
                                                             "parent_group_id": r["parent_group_id"], "label_kind": r["label_kind"],
                                                             "verified_class": r["verified_class"], "views": []})
            p["views"].append({"index": i, "transform": r["transform"], "description": r["transform_description"],
                               "seed": r["seed"], "realised": r["realised_parameters"], "file": r["generated_file"]})
        return {"summary": _read_json(self.nroot / "reports" / "nucleus_augmentation_summary.json") or {},
                "parents": list(by_parent.values()), "total_files": len(rows),
                "rules": ["Augmented files are training-only derivatives and never independent samples.",
                          "Views of an original always stay in that original's training fold.",
                          "Validation and test images are untouched originals.",
                          "No hue shifts, channel swaps or elastic deformation."]}

    def augmented_thumb(self, index: int, size: int = 240) -> Path:
        rows = _read_csv(self.nroot / "manifests" / "nucleus_augmentation_manifest.csv")
        if not 0 <= index < len(rows):
            raise NucleusError("Unknown augmented image")
        r = rows[index]
        return self._thumb(self._resolve_dataset_file(r["generated_file"]), f"aug_{hashlib.sha256(r['generated_file'].encode()).hexdigest()[:16]}", size)

    # ------------------------------------------------------------------ preprocessing preview
    def preprocessing_preview(self, image_id: str) -> bytes:
        src = self.image_original(image_id)
        with Image.open(src) as im:
            im.seek(0)
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        plane = rgb[:, :, 2]
        h, w = plane.shape
        side = max(h, w)
        sq = np.zeros((side, side), np.float32)
        sq[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = plane

        def to_img(a: np.ndarray, n: int, stretch: bool = False) -> Image.Image:
            if stretch:
                lo, hi = np.percentile(a, [1, 99.5]); a = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
            g = Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255)).resize((n, n), Image.Resampling.BOX)
            return g
        canon = np.asarray(to_img(sq, 512), dtype=np.float32) / 255.0
        model224 = to_img(canon, 224)
        from scipy import ndimage
        smooth = ndimage.gaussian_filter(canon.astype(np.float64), 2.0)
        hist = np.bincount(np.uint8(np.clip(smooth, 0, 1) * 255).ravel(), minlength=256).astype(float)
        p = hist / hist.sum(); om = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); denom = om * (1 - om)
        score = np.where(denom > 1e-12, (mu[-1] * om - mu) ** 2 / np.maximum(denom, 1e-12), 0)
        mask = smooth > (np.argmax(score) / 255.0)
        tiles = [("1. original RGB export", Image.fromarray(np.uint8(rgb * 255)).resize((256, 256), Image.Resampling.BOX)),
                 ("2. DAPI (blue) plane", to_img(plane, 256).convert("RGB")),
                 ("3. display stretch 1-99.5%", to_img(plane, 256, True).convert("RGB")),
                 ("4. canonical 512 px", to_img(canon, 256).convert("RGB")),
                 ("5. encoder input 224 px", model224.resize((256, 256), Image.Resampling.NEAREST).convert("RGB")),
                 ("6. Otsu mask (morphology)", Image.fromarray(np.uint8(mask) * 255).resize((256, 256), Image.Resampling.NEAREST).convert("RGB"))]
        from PIL import ImageDraw
        sheet = Image.new("RGB", (3 * 262, 2 * 282), "white")
        d = ImageDraw.Draw(sheet)
        for k, (label, t) in enumerate(tiles):
            x, y = (k % 3) * 262 + 3, (k // 3) * 282 + 3
            sheet.paste(t, (x, y)); d.text((x + 2, y + 260), label, fill="black")
        buf = io.BytesIO(); sheet.save(buf, "PNG")
        return buf.getvalue()

    # ------------------------------------------------------------------ results
    def results(self) -> dict[str, Any]:
        ev = self.bundle_dir / "evaluation"
        metrics = _read_json(ev / "metrics.json")
        if metrics is None:
            return {"available": False, "reason": "No exported Nucleus evaluation found (run scripts/nucleus_benchmark.py and scripts/nucleus_export.py)."}
        comparison = _read_csv(ev / "model_comparison.csv")
        per_class = [r for r in _read_csv(ev / "per_class_metrics_all.csv")
                     if r["candidate"] == f"{metrics['selected']['feature_set']}/{metrics['selected']['model']}/standard8"]
        return {"available": True, "metrics": metrics, "comparison": comparison, "selected_per_class": per_class,
                "files": self.report_files()}

    REPORT_FILES = {
        "NUCLEUS_DEMO_REPORT.md": ("report", "NUCLEUS_DEMO_REPORT.md"),
        "nucleus_dataset_audit.md": ("nreports", "nucleus_dataset_audit.md"),
        "nucleus_augmentation_report.md": ("nreports", "nucleus_augmentation_report.md"),
        "nucleus_model_comparison.md": ("nreports", "nucleus_model_comparison.md"),
        "nucleus_dataset_summary.png": ("nreports", "nucleus_dataset_summary.png"),
        "nucleus_image_manifest.csv": ("manifests", "nucleus_image_manifest.csv"),
        "nucleus_duplicate_audit.csv": ("manifests", "nucleus_duplicate_audit.csv"),
        "nucleus_augmentation_manifest.csv": ("manifests", "nucleus_augmentation_manifest.csv"),
        "nucleus_split_manifest.csv": ("manifests", "nucleus_split_manifest.csv"),
        "nucleus_labels.csv": ("annotations", "nucleus_labels.csv"),
        "annotation_instructions.md": ("annotations", "annotation_instructions.md"),
        "metrics.json": ("eval", "metrics.json"),
        "model_comparison.csv": ("eval", "model_comparison.csv"),
        "per_class_metrics_all.csv": ("eval", "per_class_metrics_all.csv"),
        "oof_predictions_selected.csv": ("eval", "oof_predictions_selected.csv"),
        "confusion_matrix_oof.png": ("eval", "confusion_matrix_oof.png"),
        "model_comparison.png": ("eval", "model_comparison.png"),
        "nucleus_all_primary.jpg": ("sheets", "nucleus_all_primary.jpg"),
        "nucleus_h1_deekshaakka.jpg": ("sheets", "nucleus_h1_deekshaakka.jpg"),
        "nucleus_duplicate_pairs.jpg": ("sheets", "nucleus_duplicate_pairs.jpg"),
        "augmentation_before_after_condition_pilot.jpg": ("sheets", "augmentation_before_after_condition_pilot.jpg"),
        "augmentation_before_after_h1_preview.jpg": ("sheets", "augmentation_before_after_h1_preview.jpg"),
        "augmentation_catalogue.jpg": ("sheets", "augmentation_catalogue.jpg"),
        "nucleus_severity_training_blocker.json": ("nreports", "nucleus_severity_training_blocker.json"),
        "nucleus_group_manifest.csv": ("manifests", "nucleus_group_manifest.csv"),
        "nucleus_label_manifest.csv": ("manifests", "nucleus_label_manifest.csv"),
        "nucleus_fold_augmentation_index.csv": ("manifests", "nucleus_fold_augmentation_index.csv"),
        "NUCLEUS_ADARSH_HANDOFF_AUDIT.md": ("reports_root", "NUCLEUS_ADARSH_HANDOFF_AUDIT.md"),
        "NUCLEUS_HPC_EXECUTION_GUIDE.md": ("hpc", "NUCLEUS_HPC_EXECUTION_GUIDE.md"),
        "NUCLEUS_HPC_TOMORROW_RUNBOOK.md": ("hpc", "NUCLEUS_HPC_TOMORROW_RUNBOOK.md"),
        # expert annotation pack (reference standard) and acquisition metadata
        "nucleus_expert_annotation_sheet.xlsx": ("annotations", "nucleus_expert_annotation_sheet.xlsx"),
        "nucleus_annotation_template.csv": ("annotations", "nucleus_annotation_template.csv"),
        "nucleus_annotation_guidelines.md": ("annotations", "nucleus_annotation_guidelines.md"),
        "nucleus_czi_metadata.csv": ("manifests", "nucleus_czi_metadata.csv"),
        # research documents
        "NUCLEUS_TAKEOVER_STATUS.md": ("reports_root", "NUCLEUS_TAKEOVER_STATUS.md"),
        "NUCLEUS_DATASET_AUDIT.md": ("reports_root", "NUCLEUS_DATASET_AUDIT.md"),
        "NUCLEUS_ALGORITHM_SELECTION_RATIONALE.md": ("reports_root", "NUCLEUS_ALGORITHM_SELECTION_RATIONALE.md"),
        "NUCLEUS_EXPERIMENT_PROTOCOL.md": ("reports_root", "NUCLEUS_EXPERIMENT_PROTOCOL.md"),
        "NUCLEUS_MODEL_SELECTION_DEFENSE.md": ("reports_root", "NUCLEUS_MODEL_SELECTION_DEFENSE.md"),
        "NUCLEUS_LITERATURE_REVIEW.md": ("reports_root", "NUCLEUS_LITERATURE_REVIEW.md"),
        "nucleus_literature_references.csv": ("reports_root", "nucleus_literature_references.csv"),
        "NUCLEUS_HPC_READINESS_REPORT.md": ("reports_root", "NUCLEUS_HPC_READINESS_REPORT.md"),
        "NUCLEUS_MINI_PROJECT_REVIEW.md": ("reports_root", "NUCLEUS_MINI_PROJECT_REVIEW.md"),
        "NUCLEUS_MINI_PROJECT_REVIEW.pptx": ("reports_root", "NUCLEUS_MINI_PROJECT_REVIEW.pptx"),
    }

    def _report_path(self, name: str) -> Path:
        if name not in self.REPORT_FILES:
            raise FileNotFoundError(name)
        kind, fname = self.REPORT_FILES[name]
        base = {"report": self.config.project_root / "reports", "nreports": self.nroot / "reports", "manifests": self.nroot / "manifests",
                "annotations": self.nroot / "annotations", "eval": self.bundle_dir / "evaluation",
                "sheets": self.nroot / "reports" / "contact_sheets", "reports_root": self.config.project_root / "reports",
                "hpc": self.config.project_root / "hpc" / "nucleus"}[kind]
        path = base / fname
        if not path.is_file():
            raise FileNotFoundError(name)
        return path

    def report_files(self) -> list[dict[str, Any]]:
        out = []
        for name in self.REPORT_FILES:
            try:
                p = self._report_path(name)
                out.append({"name": name, "bytes": p.stat().st_size})
            except FileNotFoundError:
                continue
        return out

    def report_file(self, name: str) -> Path:
        return self._report_path(name)

    # ------------------------------------------------------------------ model
    def load(self) -> None:
        with self._lock:
            if self.state == "ready":
                return
            self.state, self.error = "loading", ""
            started = time.perf_counter()
            try:
                code = str(self.bundle_dir / "code")
                if not (self.bundle_dir / "model_manifest.json").is_file():
                    raise NucleusUnavailable("Nucleus model bundle not found at exports/nucleus_final_export")
                # A different bundle's 'cornea_nucleus' may already be imported (bundle swapped after an HPC export):
                # drop it so this bundle runs its own shipped code, never another bundle's.
                loaded = sys.modules.get("cornea_nucleus")
                if loaded is not None and not str(Path(getattr(loaded, "__file__", "") or "").resolve()).startswith(str(Path(code).resolve())):
                    for name in [m for m in sys.modules if m == "cornea_nucleus" or m.startswith("cornea_nucleus.")]:
                        del sys.modules[name]
                for p in list(sys.path):
                    if p != code and (Path(p) / "cornea_nucleus").is_dir():
                        sys.path.remove(p)
                if code in sys.path:
                    sys.path.remove(code)
                sys.path.insert(0, code)
                from cornea_nucleus.nucleus.predictor import NucleusPredictor  # bundle-local package, never PAMR's cornea_ml
                self._predictor = NucleusPredictor(self.bundle_dir)
            except Exception as exc:
                self.state = "error"
                self.error = f"{type(exc).__name__}: {exc}".replace(str(self.config.project_root), ".")[:500]
                log.warning("nucleus model load failed: %s", self.error)
                return
            self.load_seconds = round(time.perf_counter() - started, 2)
            self.state = "ready"

    def require(self):
        if self.state != "ready":
            self.load()
        if self.state != "ready":
            raise NucleusUnavailable(self.error or "Nucleus model unavailable")
        return self._predictor

    def status(self) -> dict[str, Any]:
        manifest = _read_json(self.bundle_dir / "model_manifest.json") or {}
        metrics = _read_json(self.bundle_dir / "evaluation" / "metrics.json") or {}
        cv = metrics.get("cross_validation", {})
        return {"state": self.state, "error": self.error, "load_seconds": self.load_seconds,
                "bundle_present": bool(manifest), "model_version": manifest.get("model_version"), "task": manifest.get("task"),
                "notice": manifest.get("notice"), "not_for": manifest.get("not_for"), "classes": manifest.get("classes"),
                "feature_set": manifest.get("feature_set"), "estimator": manifest.get("estimator"), "params": manifest.get("params"),
                "model_sha256": manifest.get("model_sha256"), "training_rows": manifest.get("training_rows"),
                "class_counts": manifest.get("class_counts"), "created_utc": manifest.get("created_utc"),
                "cv_macro_f1_mean": cv.get("outer_macro_f1_mean"), "cv_macro_f1_sd": cv.get("outer_macro_f1_sd"),
                "cv_balanced_accuracy": cv.get("outer_balanced_accuracy_mean"),
                "task_id": manifest.get("task_id") or ("condition" if manifest else None),
                "model_kind": manifest.get("model_kind", "sklearn_pipeline") if manifest else None,
                "severity_available": self.severity_bundle(manifest) and self.state != "error",
                "severity_notice": ("Four-class severity model loaded from an expert-labelled, cross-validated bundle."
                                    if self.severity_bundle(manifest) else
                                    "Four-class severity prediction is unavailable: no expert-verified Nucleus severity labels exist."),
                "probability_note": "Model probability estimates (not calibrated). Confidence is not clinical certainty."}

    @staticmethod
    def severity_bundle(manifest: dict[str, Any] | None) -> bool:
        return bool(manifest) and manifest.get("task_id") == "severity" and tuple(manifest.get("classes") or ()) == SEVERITY_CLASSES

    def verified_severity_labels(self) -> dict[str, str]:
        out = {}
        for r in _read_csv(self.nroot / "annotations" / "nucleus_labels.csv"):
            lab = (r.get("severity_label") or "").strip()
            if lab in SEVERITY_CLASSES and (r.get("annotator") or "").strip() and (r.get("annotation_date") or "").strip():
                out[r["image_id"]] = lab
        return out

    def _store(self, db: Database, results: list[dict[str, Any]], hashes: list[str], actor: str) -> dict[str, Any]:
        batch, stamp = "nuc-" + secrets.token_hex(5), utcnow()
        for r, h in zip(results, hashes):
            r["sha256"] = h
            db.execute("INSERT INTO nucleus_predictions(batch_id, input_name, sha256, predicted_class, probabilities, confidence, uncertainty,"
                       " warnings, model_version, task, actor, created_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                       (batch, r["input"], h, r["predicted_class"], json.dumps(r["probabilities"]), r["confidence"], r["uncertainty"],
                        "; ".join(r["warnings"]), r["model_version"], r["task"], actor, stamp))
        db.audit(actor, "nucleus.predict", "nucleus_prediction_batch", batch, {"images": len(results)})
        st = self.status()
        return {"batch_id": batch, "predicted_utc": stamp, "model_version": st["model_version"], "task": st["task"],
                "notice": st["notice"], "probability_note": st["probability_note"], "severity_notice": st["severity_notice"],
                "images": len(results), "predictions": results}

    def predict_uploads(self, db: Database, files: list[tuple[str, bytes]], actor: str) -> dict[str, Any]:
        if not files:
            raise NucleusError("No images supplied")
        if len(files) > self.config.max_batch_images:
            raise NucleusError(f"At most {self.config.max_batch_images} images per batch")
        blobs, names, hashes = [], [], []
        for name, data in files:
            if len(data) > self.config.max_upload_mb * 1024 * 1024:
                raise NucleusError(f"{Path(name).name}: file exceeds {self.config.max_upload_mb} MB")
            if Path(name).suffix.lower() not in SUPPORTED:
                raise NucleusError(f"{Path(name).name}: unsupported file type")
            try:
                with Image.open(io.BytesIO(data)) as im:
                    im.verify()
            except Exception:
                raise NucleusError(f"{Path(name).name}: not a readable image") from None
            blobs.append(data); names.append(Path(name).name); hashes.append(hashlib.sha256(data).hexdigest())
        predictor = self.require()
        with self._plock:
            results = predictor.predict_images(blobs, names)
        return self._store(db, results, hashes, actor)

    # ------------------------------------------------------------------ provisional (research-derived) severity
    def _severity_rules(self):
        """Load the rule-based grader by file path as an isolated module (no cornea_ml package import, so it can never
        shadow a bundle's code). Returns (module, reference) or raises NucleusError."""
        if getattr(self, "_sr", None) is None:
            import importlib.util

            path = self.config.project_root / "src" / "cornea_ml" / "nucleus" / "severity_rules.py"
            ref_path = self.config.project_root / "reports" / "NUCLEUS_SEVERITY_VISUAL_REVIEW" / "features.json"
            if not path.is_file() or not ref_path.is_file():
                raise NucleusError("Provisional severity grading is not set up: run scripts/nucleus_provisional_grading.py")
            spec = importlib.util.spec_from_file_location("corneascope_nucleus_severity_rules", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod  # dataclasses resolve annotations through sys.modules
            spec.loader.exec_module(mod)
            ref_doc = json.loads(ref_path.read_text(encoding="utf-8"))
            if ref_doc.get("rubric_version") != mod.RUBRIC_VERSION:
                raise NucleusError("Provisional grading reference is out of date: re-run scripts/nucleus_provisional_grading.py")
            ref = mod.Reference({k: tuple(v) for k, v in ref_doc["reference_stats"].items()}, int(ref_doc["reference_n"]))
            self._sr = (mod, ref)
        return self._sr

    def provisional_severity(self, db: Database, files: list[tuple[str, bytes]], actor: str,
                             pixel_size_um: float | None = None) -> dict[str, Any]:
        """Four-class PROVISIONAL severity from measured DAPI nuclear features (docs/NUCLEUS_SEVERITY_GRADING_PROTOCOL.md).
        Output classes are always CONTROL / MILD / MODERATE / SEVERE (or INSUFFICIENT_EVIDENCE) - never condition labels."""
        import base64
        import tempfile

        if not files:
            raise NucleusError("No images supplied")
        if len(files) > self.config.max_batch_images:
            raise NucleusError(f"At most {self.config.max_batch_images} images per batch")
        mod, ref = self._severity_rules()
        results = []
        for name, data in files:
            fname = Path(name).name
            if len(data) > self.config.max_upload_mb * 1024 * 1024:
                raise NucleusError(f"{fname}: file exceeds {self.config.max_upload_mb} MB")
            if Path(name).suffix.lower() not in SUPPORTED:
                raise NucleusError(f"{fname}: unsupported file type")
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                p = Path(td) / ("upload" + Path(name).suffix.lower())
                p.write_bytes(data)
                try:
                    m = mod.assess(p, pixel_size_um, standard_export=True)
                except Exception:
                    raise NucleusError(f"{fname}: not a readable image") from None
            seg = m.pop("_seg", None)
            g = mod.grade(m, ref) if "spacing_index" in m else None
            insufficient = bool(m["insufficient_reasons"]) or g is None
            feats = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
                     for k, v in m.items() if not k.startswith("_") and k != "insufficient_reasons"}
            overlay_b64 = ""
            if seg is not None:
                buf = io.BytesIO()
                mod.overlay(seg, 384).save(buf, format="JPEG", quality=80)
                overlay_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            rationale = []
            if insufficient:
                rationale.append("Insufficient evidence: " + ("; ".join(m["insufficient_reasons"]) or "measurement failed"))
            if g:
                rationale.append(f"{g['damage_points']} damage points against the untreated-control reference (n={ref.n}); "
                                 + ("abnormal: " + "; ".join(g["reasons"]) if g["reasons"] else "no indicator outside the reference range"))
            results.append({
                "task": "corneal_endothelial_severity",
                "filename": fname,
                "sha256": hashlib.sha256(data).hexdigest(),
                "prediction": mod.INSUFFICIENT if insufficient else g["provisional_grade"],
                "candidate_grade": g["provisional_grade"] if g else None,
                "class_probabilities": g["class_probabilities"] if g else None,
                "probability_note": "Rule-derived grade likelihoods (smoothed point cut-offs), NOT calibrated probabilities.",
                "confidence": 0.0 if g is None else (min(g["confidence"], 0.3) if insufficient else g["confidence"]),
                "measured_features": feats,
                "robust_z": g["robust_z"] if g else {},
                "grading_rationale": " ".join(rationale),
                "evidence_status": "INSUFFICIENT_EVIDENCE" if insufficient else "PROVISIONAL",
                "rubric_version": mod.RUBRIC_VERSION,
                "overlay": overlay_b64,
            })
        db.audit(actor, "nucleus.severity_provisional", "nucleus", f"{len(results)} images",
                 {"grades": dict(Counter(r["prediction"] for r in results))})
        return {"task": "corneal_endothelial_severity", "evidence_status": "PROVISIONAL",
                "validated": False,
                "notice": ("Research-derived PROVISIONAL grading from DAPI nuclear measurements. Not expert-validated, not a "
                           "clinical diagnosis. Cell boundaries, hexagonality and junction integrity are not measurable from a "
                           "nuclear stain. Expert-validated severity prediction remains unavailable until expert grades exist."),
                "classes": list(mod.GRADES), "rubric_version": mod.RUBRIC_VERSION, "reference_n": ref.n,
                "images": len(results), "predictions": results}

    # ------------------------------------------------------------------ four-class AI severity (synthetic benchmark)
    @property
    def ai_bundle_dir(self) -> Path:
        return getattr(self.config, "nucleus_ai_bundle_override", None) or \
            (self.config.project_root / "exports" / "nucleus_severity_ai")

    def ai_status(self) -> dict[str, Any]:
        m = _read_json(self.ai_bundle_dir / "model_manifest.json")
        if not m:
            return {"available": False, "loaded": False,
                    "notice": "AI severity bundle not found at exports/nucleus_severity_ai"}
        keep = ("model_version", "task_id", "classes", "model_kind", "backbone", "feature_set", "input_size", "tta",
                "training_images", "training_parents", "synthesis", "levels", "cv_protocol", "cv_results",
                "real_image_check", "evidence_status", "notice", "exported", "selection")
        comparison = (self.ai_bundle_dir / "comparison.md")
        return {"available": True, "loaded": getattr(self, "_ai", None) is not None,
                "manifest": {k: m[k] for k in keep if k in m},
                "comparison_md": comparison.read_text(encoding="utf-8") if comparison.is_file() else ""}

    def ai_demo(self) -> list[dict[str, Any]]:
        """Held-out demo images (datasets/Nucleus/synthetic_demo/demo_manifest.csv): parents never seen by the model."""
        rows = _read_csv(self.nroot / "synthetic_demo" / "demo_manifest.csv")
        return [{"index": i, "file": r["file"], "name": Path(r["file"]).name, "kind": r["kind"],
                 "expected": r["expected"].split(" ")[0]} for i, r in enumerate(rows)]

    def ai_demo_file(self, index: int) -> Path:
        rows = _read_csv(self.nroot / "synthetic_demo" / "demo_manifest.csv")
        if not 0 <= index < len(rows):
            raise NucleusError("Unknown demo image")
        base = (self.nroot / "synthetic_demo").resolve()
        p = (base / rows[index]["file"]).resolve()
        if base not in p.parents or not p.is_file():
            raise NucleusError("Unknown demo image")
        return p

    def _severity_ai(self):
        if getattr(self, "_ai", None) is None:
            with self._lock:
                if getattr(self, "_ai", None) is None:
                    import importlib.util

                    if not (self.ai_bundle_dir / "model_manifest.json").is_file():
                        raise NucleusUnavailable("AI severity bundle not found at exports/nucleus_severity_ai")
                    rules, _ = self._severity_rules()
                    path = self.config.project_root / "src" / "cornea_ml" / "nucleus" / "severity_ai.py"
                    spec = importlib.util.spec_from_file_location("corneascope_nucleus_severity_ai", path)
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[spec.name] = mod
                    spec.loader.exec_module(mod)
                    self._ai = mod.SeverityAI(self.ai_bundle_dir, rules)
        return self._ai

    def ai_severity(self, db: Database, files: list[tuple[str, bytes]], actor: str) -> dict[str, Any]:
        """Four-class severity (Control / Mild / Moderate / Severe) from the exported AI model."""
        import base64

        if not files:
            raise NucleusError("No images supplied")
        if len(files) > self.config.max_batch_images:
            raise NucleusError(f"At most {self.config.max_batch_images} images per batch")
        model = self._severity_ai()
        rules, _ = self._severity_rules()
        man = model.manifest
        results, stamp, batch = [], utcnow(), "sev-" + secrets.token_hex(5)
        for name, data in files:
            fname = Path(name).name
            if len(data) > self.config.max_upload_mb * 1024 * 1024:
                raise NucleusError(f"{fname}: file exceeds {self.config.max_upload_mb} MB")
            if Path(name).suffix.lower() not in SUPPORTED:
                raise NucleusError(f"{fname}: unsupported file type")
            try:
                with Image.open(io.BytesIO(data)) as im:
                    img = im.convert("RGB")
            except Exception:
                raise NucleusError(f"{fname}: not a readable image") from None
            with self._plock:
                r = model.predict(img)
            seg = r.pop("_seg", None)
            overlay_b64 = ""
            if seg is not None:
                buf = io.BytesIO()
                rules.overlay(seg, 384).save(buf, format="JPEG", quality=80)
                overlay_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
            warnings = []
            if r["measured_features"].get("nuclei_count", 0) < rules.MIN_NUCLEI:
                warnings.append("few nuclei segmented: measurements are noisy")
            if r["margin"] < 0.2:
                warnings.append("low margin between the two most likely grades")
            h = hashlib.sha256(data).hexdigest()
            results.append({"filename": fname, "sha256": h, **r, "warnings": warnings, "overlay": overlay_b64,
                            "model_version": man["model_version"]})
            db.execute("INSERT INTO nucleus_predictions(batch_id, input_name, sha256, predicted_class, probabilities, confidence,"
                       " uncertainty, warnings, model_version, task, actor, created_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                       (batch, fname, h, r["predicted_class"], json.dumps(r["probabilities"]), r["confidence"],
                        f"margin {r['margin']}", "; ".join(warnings), man["model_version"], "severity_ai", actor, stamp))
        db.audit(actor, "nucleus.severity_ai", "nucleus_prediction_batch", batch,
                 {"grades": dict(Counter(r["predicted_class"] for r in results))})
        return {"batch_id": batch, "predicted_utc": stamp, "task": "corneal_endothelial_severity",
                "model_version": man["model_version"], "evidence_status": man.get("evidence_status"),
                "notice": man.get("notice"), "classes": list(SEVERITY_CLASSES),
                "probability_note": "Model probabilities (multinomial logistic regression, not calibrated on real tissue).",
                "images": len(results), "predictions": results}

    def predict_dataset(self, db: Database, image_ids: list[str], actor: str) -> dict[str, Any]:
        by_id = self._by_id()
        if not image_ids or len(image_ids) > self.config.max_batch_images:
            raise NucleusError("Choose between 1 and the batch limit of images")
        paths = []
        for i in image_ids:
            if i not in by_id:
                raise NucleusError("Unknown image")
            paths.append(self._resolve_dataset_file(by_id[i]["relative_path"]))
        predictor = self.require()
        with self._plock:
            results = predictor.predict_images(paths, [by_id[i]["filename"] for i in image_ids])
        severity = self.severity_bundle(_read_json(self.bundle_dir / "model_manifest.json"))
        labels = self.verified_severity_labels() if severity else {}
        for r, i in zip(results, image_ids):
            row = by_id[i]
            r["image_id"] = i
            r["recorded_condition"] = row["condition"]
            if severity:
                r["recorded_severity"] = labels.get(i, "")
            r["used_in_training"] = (i in labels) if severity else row["model_eligible"] == "True"
            r["evaluation_note"] = ("training image: functional check only, NOT an accuracy estimate (see cross-validation)"
                                    if r["used_in_training"] else "not used in training: technical inference only (no ground truth)")
        return self._store(db, results, [by_id[i]["sha256"] for i in image_ids], actor)

    # ------------------------------------------------------------------ annotations (severity, Nucleus only)
    def annotations(self, db: Database) -> list[dict[str, Any]]:
        return db.query("SELECT * FROM nucleus_annotations ORDER BY updated_utc DESC")

    def annotate(self, db: Database, body: dict[str, Any], actor: str) -> dict[str, Any]:
        image_id = str(body.get("image_id", ""))
        label = str(body.get("severity_label", ""))
        row = self._by_id().get(image_id)
        if not row or row["scope"] != "primary" or row["duplicate_role"] != "representative":
            raise NucleusError("Annotate unique primary Nucleus images only (duplicates inherit the representative's label)")
        if label not in SEVERITY_CLASSES:
            raise NucleusError("severity_label must be one of Control, Mild, Moderate, Severe (chosen explicitly by an expert)")
        fields = {k: str(body.get(k, ""))[:500] for k in ("confidence", "specimen_id", "notes")}
        if fields["confidence"] and fields["confidence"] not in ("low", "medium", "high"):
            raise NucleusError("confidence must be low, medium or high")
        stamp = utcnow()
        existing = db.one("SELECT * FROM nucleus_annotations WHERE image_id = ?", (image_id,))
        if existing:
            db.execute("UPDATE nucleus_annotations SET severity_label=?, confidence=?, specimen_id=?, notes=?, annotator=?, "
                       "revision=revision+1, updated_utc=? WHERE image_id=?",
                       (label, fields["confidence"], fields["specimen_id"], fields["notes"], actor, stamp, image_id))
        else:
            db.execute("INSERT INTO nucleus_annotations(image_id, severity_label, confidence, specimen_id, notes, annotator, created_utc, updated_utc)"
                       " VALUES(?,?,?,?,?,?,?,?)", (image_id, label, fields["confidence"], fields["specimen_id"], fields["notes"], actor, stamp, stamp))
        db.audit(actor, "nucleus.annotate", "nucleus_image", image_id, {"label": label, "previous": existing["severity_label"] if existing else None})
        return db.one("SELECT * FROM nucleus_annotations WHERE image_id = ?", (image_id,)) or {}

    def delete_annotation(self, db: Database, image_id: str, actor: str) -> None:
        if not db.one("SELECT id FROM nucleus_annotations WHERE image_id = ?", (image_id,)):
            raise NucleusError("No annotation for that image")
        db.execute("DELETE FROM nucleus_annotations WHERE image_id = ?", (image_id,))
        db.audit(actor, "nucleus.annotation_delete", "nucleus_image", image_id, {})

    def readiness(self, db: Database) -> dict[str, Any]:
        by_id = self._by_id()
        unique = [r for r in self.manifest() if r["scope"] == "primary" and r["duplicate_role"] == "representative"]
        anns = db.query("SELECT image_id, severity_label, specimen_id FROM nucleus_annotations")
        groups: dict[str, set[str]] = {c: set() for c in SEVERITY_CLASSES}
        for a in anns:
            r = by_id.get(a["image_id"])
            if r:
                groups[a["severity_label"]].add(a["specimen_id"] or r["leakage_group"])
        checks = [{"check": f"{c}: >= {MIN_GROUPS_PER_CLASS} independent groups", "value": len(groups[c]), "passed": len(groups[c]) >= MIN_GROUPS_PER_CLASS}
                  for c in SEVERITY_CLASSES]
        return {"unique_images": len(unique), "annotated": len(anns), "by_class": dict(Counter(a["severity_label"] for a in anns)),
                "groups_by_class": {c: len(v) for c, v in groups.items()}, "checks": checks,
                "ready_for_training": all(c["passed"] for c in checks),
                "next_step": "Export the label CSV, copy it to datasets/Nucleus/annotations/nucleus_labels.csv after expert review, then run "
                             "scripts/nucleus_augment.py and scripts/nucleus_benchmark.py --task severity."}

    def pipeline_status(self, db: Database) -> dict[str, Any]:
        """End-to-end readiness: labels -> HPC package -> HPC outputs -> exported severity model -> app."""
        root = self.config.project_root
        labels = self.verified_severity_labels()
        label_rows = _read_csv(self.nroot / "annotations" / "nucleus_labels.csv")
        blocker = _read_json(self.nroot / "reports" / "nucleus_severity_training_blocker.json") or {}
        manifest = _read_json(self.bundle_dir / "model_manifest.json") or {}
        hpc_dir = root / "hpc" / "nucleus"
        stages_dir = root / "runs_hpc" / "stages"
        stages: dict[str, str] = {}
        if stages_dir.is_dir():
            for f in sorted(stages_dir.iterdir()):
                if f.suffix in (".done", ".failed", ".blocked", ".running"):
                    stages[f.stem] = f.suffix[1:]
        selection = _read_json(root / "runs_hpc" / "comparison" / "selection.json")
        by_class = dict(Counter(labels.values()))
        labels_ready = not blocker.get("problems") and len(by_class) == 4
        steps = [
            {"step": "Dataset audit, duplicate grouping and manifests", "state": "done" if self.manifest() else "pending"},
            {"step": "Training-only augmentation and previews",
             "state": "done" if (self.nroot / "manifests" / "nucleus_augmentation_manifest.csv").is_file() else "pending"},
            {"step": "Expert severity labels (>= 2 independent groups per class)", "state": "done" if labels_ready else "blocked",
             "detail": f"{len(labels)} verified of {len(label_rows)} unique images; by class {by_class or 'none'}"},
            {"step": "HPC package and execution guide",
             "state": "done" if (hpc_dir / "NUCLEUS_HPC_EXECUTION_GUIDE.md").is_file() else "pending"},
            {"step": "HPC run outputs returned (runs_hpc/)", "state": "done" if selection else ("partial" if stages else "pending"),
             "detail": ", ".join(f"{k}: {v}" for k, v in stages.items()) or "no runs_hpc/ folder yet"},
            {"step": "Validated four-class severity model exported and loaded",
             "state": ("done" if self.severity_bundle(manifest) and self.state == "ready"
                       else "ready_to_load" if self.severity_bundle(manifest) else "pending"),
             "detail": f"current bundle task: {manifest.get('task_id') or ('condition' if manifest else 'none')}"},
        ]
        return {"steps": steps, "verified_labels": len(labels), "verified_by_class": by_class, "unique_images": len(label_rows),
                "blocker_problems": blocker.get("problems", []), "hpc_stages": stages,
                "hpc_selection": (selection or {}).get("selected"),
                "bundle_task": manifest.get("task_id") or ("condition" if manifest else None),
                "app_annotations": self.readiness(db)}

    def analysis_report(self, db: Database) -> str:
        """Markdown snapshot of the current Nucleus state (dataset, labels, model, validation, readiness)."""
        o = self.overview(db)
        st, pipe = o["model"], self.pipeline_status(db)
        s = o["summary"]
        res = self.results()
        lines = ["# CorneaScope Nucleus analysis report", "", f"Generated {utcnow()} UTC.", "",
                 "## Dataset", "", "| quantity | value |", "|---|---|"]
        for k in ("primary_files", "unique_primary_images_by_sha256", "exact_duplicate_pairs", "model_eligible_condition_pilot",
                  "model_eligible_leakage_groups"):
            if k in s:
                lines.append(f"| {k.replace('_', ' ')} | {s[k]} |")
        lines += ["", "## Severity labels", "",
                  f"Verified expert labels: **{pipe['verified_labels']}** of {pipe['unique_images']} unique images; "
                  f"by class {pipe['verified_by_class'] or 'none'}."]
        lines += [f"- {p}" for p in pipe["blocker_problems"]]
        lines += ["", "## Model", "", f"- Bundle task: **{st.get('task') or 'none'}** (`{st.get('model_version')}`)",
                  f"- Severity prediction available: **{'yes' if st['severity_available'] else 'no'}** - {st['severity_notice']}",
                  f"- Notice: {st.get('notice') or '-'}"]
        if st.get("cv_macro_f1_mean") is not None:
            lines.append(f"- Cross-validated macro-F1 {st['cv_macro_f1_mean']:.3f} +- {st.get('cv_macro_f1_sd') or 0:.3f}; "
                         f"balanced accuracy {st.get('cv_balanced_accuracy') or 0:.3f}")
        if res.get("available"):
            pooled = res["metrics"].get("cross_validation", {}).get("pooled_oof_first_repeat", {})
            if pooled.get("per_class"):
                lines += ["", "| class | precision | recall | F1 | n |", "|---|---|---|---|---|"]
                lines += [f"| {c} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
                          for c, v in pooled["per_class"].items()]
        lines += ["", "## Pipeline readiness", "", "| step | state | detail |", "|---|---|---|"]
        lines += [f"| {x['step']} | {x['state']} | {x.get('detail', '')} |" for x in pipe["steps"]]
        lines += ["", "Predictions are stored in the CorneaScope database (`nucleus_predictions`).",
                  "This report is a research summary, not a clinical assessment.", ""]
        return "\n".join(lines)

    def export_labels(self, db: Database, actor: str) -> tuple[str, str]:
        anns = {a["image_id"]: a for a in self.annotations(db)}
        buf = io.StringIO()
        fields = ["image_id", "relative_path", "filename", "condition", "magnification", "acquisition_group", "leakage_group", "severity_label",
                  "annotator", "annotation_date", "confidence", "specimen_id", "field_id", "condition_hint", "notes"]
        w = csv.DictWriter(buf, fieldnames=fields)
        w.writeheader()
        for r in self.manifest():
            if r["scope"] != "primary" or r["duplicate_role"] != "representative":
                continue
            a = anns.get(r["image_id"], {})
            w.writerow({"image_id": r["image_id"], "relative_path": r["relative_path"], "filename": r["filename"], "condition": r["condition"],
                        "magnification": r["magnification"], "acquisition_group": r["acquisition_group"], "leakage_group": r["leakage_group"],
                        "severity_label": a.get("severity_label", ""), "annotator": a.get("annotator", ""),
                        "annotation_date": (a.get("updated_utc") or "")[:10], "confidence": a.get("confidence", ""),
                        "specimen_id": a.get("specimen_id", ""), "field_id": r.get("field_id", ""), "condition_hint": "", "notes": a.get("notes", "")})
        name = f"nucleus_labels_{utcnow().replace(':', '').replace('-', '')}.csv"
        self.config.exports_dir.mkdir(parents=True, exist_ok=True)
        (self.config.exports_dir / name).write_text(buf.getvalue(), encoding="utf-8")
        db.audit(actor, "nucleus.labels_export", "nucleus_labels", name, {"labelled": len(anns)})
        return name, buf.getvalue()
