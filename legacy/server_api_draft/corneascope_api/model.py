"""AI inference endpoints' engine: the actual exported three-group model, never rebuilt.

- Loads the exported bundle through app.corneascope.inference (GroupPredictor), which validates
  SHA-256 integrity, class map and preprocessing, and calls the bundle's own predict.py
  unchanged. No approximate model, no checkpoint substitution, no retraining at startup.
- Inference runs through a background warm-up + lock so the API starts even when the model
  stack is slow/unavailable (GPU-less machines included).
- Severity predictions are permanently gated: a valid, separately trained severity model must
  exist (app.corneascope.severity discovery) before any severity interface activates.
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .config import app_settings, settings
from .db import Database, utcnow


class InferenceError(RuntimeError):
    """Raised with a user-facing message when inference cannot run."""

_state_lock = threading.Lock()
_state: dict[str, Any] = {"state": "not_started", "detail": "", "predictor": None, "info": None, "since": ""}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def status() -> dict[str, Any]:
    with _state_lock:
        snapshot = dict(_state)
    snapshot.pop("predictor", None)
    return snapshot


def warm_up(background: bool = True) -> threading.Thread | None:
    """Start loading the exported model. Returns quickly; check status()."""

    def _load():
        with _state_lock:
            _state.update(state="loading", detail="loading exported bundle (this can take a while on first run)",
                          since=_now())
        try:
            from app.corneascope.inference import BundleError, GroupPredictor, locate_bundle

            settings_app = app_settings()
            info = locate_bundle(settings_app)
            started = time.time()
            predictor = GroupPredictor(info)
            with _state_lock:
                _state.update(state="ready", detail=f"loaded in {time.time() - started:.1f}s", predictor=predictor,
                              info=info, since=_now())
        except Exception as exc:  # noqa: BLE001 - surfaced verbatim to the AI page (no stack traces)
            with _state_lock:
                _state.update(state="error", detail=f"{type(exc).__name__}: {exc}", since=_now())

    with _state_lock:
        if _state["state"] in {"loading", "ready"}:
            return None
        _state.update(state="loading", detail="queued", since=_now())
    if background:
        thread = threading.Thread(target=_load, name="corneascope-model-warmup", daemon=True)
        thread.start()
        return thread
    _load()
    return None


def predictor() -> Any:
    with _state_lock:
        return _state["predictor"]


def predict_uploaded_files(database: Database, files: list[tuple[str, bytes]], actor: str,
                           is_demo: bool = False) -> list[dict[str, Any]]:
    """Store uploads locally, run real inference, persist a prediction record per file."""
    if not files:
        raise InferenceError("No image files were provided.")
    current = status()
    if current["state"] == "error":
        raise InferenceError(f"The exported model could not be loaded: {current['detail']}")
    if current["state"] != "ready" or predictor() is None:
        raise InferenceError("The model is still warming up; retry in a few moments (check model status).")
    cfg = settings()
    run_id = uuid.uuid4().hex[:12]
    stored_records: list[dict[str, Any]] = []
    upload_dir = cfg.uploads_dir / run_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    paths: list = []
    from .inference import inspect_image  # local import: app.corneascope import cost only when used

    for index, (name, data) in enumerate(files):
        meta = inspect_image(data, name)  # validates decodability + supported suffix
        safe = f"{index:04d}_{MAXNAME(name)}"
        target = upload_dir / safe
        target.write_bytes(data)
        paths.append(target)
        stored_records.append({"input_file": MAXNAME(name), "stored_path": str(target.relative_to(cfg.uploads_dir)),
                               "sha256": hashlib.sha256(data).hexdigest(), "meta": meta})
    started = time.time()
    database_ref = database
    rows = predictor().predict_paths(paths)
    runtime_ms = int((time.time() - started) * 1000)
    import json as _json
    out: list[dict[str, Any]] = []
    for record, row in zip(stored_records, rows):
        probs = {c: row[f"probability_{c}"] for c in ("h7", "hm7", "m7") if f"probability_{c}" in row}
        database_ref.execute(
            "INSERT INTO ai_predictions(run_id, input_file, stored_path, sha256, predicted_source_group,"
            " probs_json, runtime_ms, is_demo, predicted_utc) VALUES(?,?,?,?,?,?,?,?,?)",
            (run_id, record["input_file"], record["stored_path"], record["sha256"],
             row["predicted_source_group"], _json.dumps(probs),
             max(1, runtime_ms // max(1, len(rows))), 1 if is_demo else 0, utcnow()),
        )
        out.append({**row, "run_id": run_id, "sha256": record["sha256"], "stored_path": record["stored_path"],
                    "runtime_ms": max(1, runtime_ms // max(1, len(rows))), "image_meta": record["meta"]})
    database.audit(actor, "ai.predict", "ai_prediction", run_id,
                   {"files": [r["input_file"] for r in stored_records], "demo": is_demo})
    return out


def MAXNAME(name: str) -> str:
    return (name or "image.bin")[-80:]


def recent_predictions(database: Database, limit: int = 50) -> list[dict[str, Any]]:
    return database.query("SELECT * FROM ai_predictions ORDER BY id DESC LIMIT ?", (limit,))


def severity_status() -> dict[str, Any]:
    """True gating: only a separately trained, verified severity model enables severity prediction."""
    try:
        from app.corneascope.severity import discover_severity_models

        candidates = discover_severity_models(app_settings())
        valid = [c for c in candidates if c.valid]
        return {
            "enabled": bool(valid),
            "message": ("A verified severity model was found; the severity interface is available."
                        if valid else
                        "Severity prediction unavailable — no verified expert-labelled four-class training "
                        "dataset or trained severity model is currently available. Do not relabel "
                        "h7/hm7/m7 and do not treat Nucleus images as controls; see the annotation workspace."),
            "candidates": [{"directory": str(c.directory), "valid": c.valid, "reasons": c.reasons} for c in candidates],
        }
    except Exception as exc:  # noqa: BLE001
        return {"enabled": False, "message": f"Severity discovery failed: {type(exc).__name__}: {exc}",
                "candidates": []}
