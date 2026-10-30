"""Real exported h7/hm7/m7 model, loaded once from the verified bundle and cached.

Inference goes through the bundle's own ``predict.py`` (handcrafted features + frozen DINOv2-small
embedding + pickled linear SVM) via the already-validated wrapper in ``app/corneascope/inference.py``.
Nothing is retrained or rebuilt. The model never produces severity labels.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any

from . import GROUP_CLASSES, SOURCE_GROUP_NOTICE
from .config import AppConfig
from .db import Database, utcnow

log = logging.getLogger("corneascope.ai")
PROBABILITY_NOTE = ("SVM probability estimates (internal Platt scaling); not calibrated for clinical use. "
                    "The model was trained on 64 images; outputs describe resemblance to a source group only.")


class ModelUnavailable(RuntimeError):
    pass


def _corneascope():
    """Import the project's validated Streamlit-free inference helpers from app/corneascope."""
    from .config import PROJECT_ROOT
    app_dir = str(PROJECT_ROOT / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import corneascope.artifacts as artifacts
    import corneascope.config as cs_config
    import corneascope.inference as inference
    import corneascope.severity as severity
    return cs_config, inference, artifacts, severity


def research_settings(config: AppConfig):
    cs_config, *_ = _corneascope()
    settings = cs_config.load_settings(project_root=config.project_root)
    changes = {}
    if config.bundle_dirs_override is not None:
        changes["bundle_dirs"] = tuple(config.bundle_dirs_override)
    if config.export_zip_override is not None:
        changes["export_zip"] = config.export_zip_override
    if changes:
        changes["app_data_dir"] = config.data_dir / "research_cache"
    return dataclasses.replace(settings, **changes) if changes else settings


def _scrub(message: str, config: AppConfig) -> str:
    """Remove absolute local paths from user-facing error messages."""
    for root in {str(config.project_root), str(config.project_root).replace("\\", "/")}:
        message = message.replace(root, ".")
    return message[:500]


class ModelService:
    def __init__(self, config: AppConfig):
        self.config = config
        self.state = "not_loaded"
        self.error = ""
        self.load_seconds: float | None = None
        self.info = None
        self._predictor = None
        self._load_lock = threading.Lock()
        self._predict_lock = threading.Lock()

    # ------------------------------------------------------------- loading
    def load(self) -> None:
        with self._load_lock:
            if self.state == "ready":
                return
            self.state, self.error = "loading", ""
            started = time.perf_counter()
            try:
                _, inference, _, _ = _corneascope()
                settings = research_settings(self.config)
                info = inference.locate_bundle(settings)
                predictor = inference.GroupPredictor(info)
            except Exception as exc:  # BundleError or import/runtime failure; surfaced as a clear status
                self.state = "error"
                self.error = _scrub(f"{exc}" if type(exc).__name__ == "BundleError" else f"{type(exc).__name__}: {exc}", self.config)
                log.warning("model load failed: %s", self.error)
                return
            self.info, self._predictor = info, predictor
            self.load_seconds = round(time.perf_counter() - started, 2)
            self.state = "ready"
            log.info("exported model loaded in %.1fs", self.load_seconds)

    def require(self):
        if self.state != "ready":
            self.load()
        if self.state != "ready":
            raise ModelUnavailable(self.error or "The exported model is not available.")
        return self._predictor

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {"state": self.state, "error": self.error, "load_seconds": self.load_seconds,
                               "notice": SOURCE_GROUP_NOTICE, "classes": list(GROUP_CLASSES),
                               "probability_note": PROBABILITY_NOTE, "device": "cpu"}
        if self.info is not None:
            m = self.info.manifest
            ck = m.get("checkpoint", {})
            metrics = {}
            metrics_file = self.info.directory / "evaluation" / "metrics_selected.json"
            if metrics_file.is_file():
                raw = json.loads(metrics_file.read_text(encoding="utf-8"))
                oof = raw.get("out_of_fold", {})
                metrics = {"outer_fold_macro_f1_mean": raw.get("outer_fold_macro_f1_mean"),
                           "outer_fold_macro_f1_sd": raw.get("outer_fold_macro_f1_sd"),
                           "oof_macro_f1": oof.get("macro_f1"), "oof_balanced_accuracy": oof.get("balanced_accuracy"),
                           "source": "bundle evaluation/metrics_selected.json"}
            out.update({
                "model_id": self.info.model_id, "selected_model": m.get("selected_model"), "task": m.get("task"),
                "not_for": m.get("not_for"), "model_sha256": m.get("model_sha256"), "training_rows": m.get("training_rows"),
                "class_counts": m.get("class_counts"), "backbone": f"{ck.get('model_id')}@{str(ck.get('revision', ''))[:12]}",
                "bundle_origin": self.info.origin, "bundle_created_utc": m.get("bundle_created_utc"),
                "versions_at_export": m.get("versions_at_export"), "metrics": metrics,
                "preprocessing": {"handcrafted": self.info.preprocessing.get("handcrafted", {}).get("resize"),
                                  "dinov2": self.info.preprocessing.get("dinov2", {}).get("processor"),
                                  "input": self.info.preprocessing.get("input")},
            })
        return out

    # ------------------------------------------------------------- prediction
    def _run(self, db: Database, paths: list[Path], names: list[str], stored: list[str], hashes: list[str],
             origin: str, actor: str) -> dict[str, Any]:
        predictor = self.require()
        started = time.perf_counter()
        with self._predict_lock:
            rows = predictor.predict_paths(paths)
        elapsed_ms = (time.perf_counter() - started) * 1000
        batch = "ai-" + secrets.token_hex(5)
        stamp = utcnow()
        out_rows = []
        for row, name, stored_name, digest in zip(rows, names, stored, hashes):
            probs = {c: float(row[f"probability_{c}"]) for c in GROUP_CLASSES}
            label = row["predicted_source_group"]
            if label not in GROUP_CLASSES:
                raise ModelUnavailable(f"Model returned unexpected label {label!r}")
            per_image = elapsed_ms / max(len(rows), 1)
            db.execute(
                "INSERT INTO predictions(batch_id, input_name, stored_name, sha256, origin, predicted_group, probabilities,"
                " runtime_ms, model_id, actor, created_utc) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (batch, name, stored_name, digest, origin, label, json.dumps(probs), per_image, self.info.model_id, actor, stamp))
            out_rows.append({"input_file": name, "sha256": digest, "predicted_source_group": label, "probabilities": probs,
                             "runtime_ms_per_image": round(per_image, 1)})
        db.audit(actor, "ai.predict", "prediction_batch", batch, {"images": len(out_rows), "origin": origin})
        return {"batch_id": batch, "predicted_utc": stamp, "model_id": self.info.model_id,
                "prediction_target": "experimental source group h7 / hm7 / m7 (PAMR, 7-day hypothermia series)",
                "notice": SOURCE_GROUP_NOTICE, "probability_note": PROBABILITY_NOTE,
                "runtime_ms_total": round(elapsed_ms, 1), "images": len(out_rows), "predictions": out_rows}

    def predict_uploads(self, db: Database, files: list[tuple[str, bytes]], actor: str) -> dict[str, Any]:
        _, inference, _, _ = _corneascope()
        if not files:
            raise ValueError("No images supplied")
        if len(files) > self.config.max_batch_images:
            raise ValueError(f"At most {self.config.max_batch_images} images per batch")
        self.config.uploads_dir.mkdir(parents=True, exist_ok=True)
        paths, names, stored, hashes, metas = [], [], [], [], []
        for name, data in files:
            if len(data) > self.config.max_upload_mb * 1024 * 1024:
                raise ValueError(f"{Path(name).name}: file exceeds {self.config.max_upload_mb} MB")
            metas.append(inference.inspect_image(data, name))  # raises ValueError for unsupported/corrupt files
            digest = hashlib.sha256(data).hexdigest()
            target = self.config.uploads_dir / f"{digest[:24]}{Path(name).suffix.lower()}"
            if not target.exists():
                target.write_bytes(data)
            paths.append(target); names.append(Path(name).name); stored.append(target.name); hashes.append(digest)
        result = self._run(db, paths, names, stored, hashes, "upload", actor)
        for row, meta in zip(result["predictions"], metas):
            row["image"] = meta
        return result

    def predict_folder(self, db: Database, relative: str, actor: str) -> dict[str, Any]:
        _, inference, _, _ = _corneascope()
        root = self.config.project_root.resolve()
        target = (root / relative).resolve()
        if root not in target.parents and target != root:
            raise ValueError("Folder must be inside the project directory")
        if self.config.data_dir.resolve() in target.parents or target == self.config.data_dir.resolve():
            raise ValueError("Choose a research image folder, not the app data folder")
        files, total = inference.collect_directory(target, self.config.max_batch_images)
        if not files:
            raise ValueError("No supported images found in that folder")
        names = [p.relative_to(root).as_posix() for p in files]
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
        result = self._run(db, files, names, names, hashes, "folder", actor)
        result["folder"] = target.relative_to(root).as_posix()
        result["folder_total_images"] = total
        result["truncated"] = total > len(files)
        return result

    def samples(self) -> list[dict[str, str]]:
        if self.info is None:
            return []
        import csv
        expected = self.info.directory / "sample_inputs" / "expected_predictions.csv"
        if not expected.is_file():
            return []
        with expected.open(newline="", encoding="utf-8") as fh:
            return [{"name": r["input_file"], "recorded_source_group": r["input_file"].split("_")[0],
                     "note": "Training image bundled with the export (functional check only, not an accuracy estimate)"}
                    for r in csv.DictReader(fh)]

    def sample_path(self, name: str) -> Path:
        if self.info is None:
            raise ModelUnavailable("Model bundle not loaded")
        allowed = {s["name"] for s in self.samples()}
        if name not in allowed:
            raise FileNotFoundError(name)
        return self.info.directory / "sample_inputs" / name

    def predict_samples(self, db: Database, names: list[str], actor: str) -> dict[str, Any]:
        self.require()
        paths = [self.sample_path(n) for n in names]
        hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
        return self._run(db, paths, names, names, hashes, "bundle_sample", actor)
