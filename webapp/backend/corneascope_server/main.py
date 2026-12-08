"""FastAPI application: REST API under /api plus the built PWA (webapp/frontend/dist) at /.

Run (from the project root):
    .venv_app\\Scripts\\python.exe -m uvicorn corneascope_server.main:create_app --factory --app-dir webapp/backend --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import secrets
import threading
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from . import DEMO_NOTICE, MVP_NOTICE, SEVERITY_UNAVAILABLE, SOURCE_GROUP_NOTICE, __version__
from . import alerts as alert_engine
from . import demo, inventory, rules, storage
from .ai import ModelService, ModelUnavailable
from .config import AppConfig, load_config
from .db import Database, utcnow
from .notify import Notifier
from .results import benchmark_payload, report_file
from .schemas import (AlertActionIn, AnnotationIn, FolderIn, ItemIn, LoginIn, ReadingIn, SamplesIn, ScenarioIn,
                      SensorReadingIn, UnitIn)
from .security import AuthError, LoginThrottle, has_role, login, logout, resolve_token, sensor_key_hash, sync_users
from .settings_store import SECTIONS, SettingsError, all_settings, get_section, update_section
from .severity import AnnotationError, SeverityWorkspace
from .nucleus import NucleusError, NucleusService, NucleusUnavailable

log = logging.getLogger("corneascope")
COOKIE = "cs_session"
DOMAIN_ERRORS = (storage.StorageError, inventory.InventoryError, alert_engine.AlertError, demo.DemoError,
                 SettingsError, AnnotationError, NucleusError)


class Services:
    def __init__(self, config: AppConfig):
        self.config = config
        config.data_dir.mkdir(parents=True, exist_ok=True)
        self.db = Database(config.database)
        self.notifier = Notifier(self.db, config)
        self.model = ModelService(config)
        self.severity = SeverityWorkspace(config)
        self.nucleus = NucleusService(config, self.db)
        self.throttle = LoginThrottle()
        self.user_problems = sync_users(self.db, config.users)
        self.scheduler_last: dict[str, Any] = {"last_run_utc": None, "last_error": "", "runs": 0}

    def tick(self) -> None:
        try:
            demo.simulator_tick(self.db, self.notifier)
            alert_engine.sweep(self.db, self.notifier)
            self.notifier.deliver_pending()
            self.scheduler_last.update(last_run_utc=utcnow(), last_error="", runs=self.scheduler_last["runs"] + 1)
        except Exception as exc:  # keep the loop alive; record the failure
            log.exception("scheduler tick failed")
            self.scheduler_last.update(last_error=f"{type(exc).__name__}", last_run_utc=utcnow())


def create_app(config: AppConfig | None = None) -> FastAPI:
    config = config or load_config()
    svc = Services(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        task = None
        if config.preload_model:
            threading.Thread(target=svc.model.load, name="model-preload", daemon=True).start()
            threading.Thread(target=svc.nucleus.load, name="nucleus-model-preload", daemon=True).start()
        if config.scheduler_enabled:
            async def loop():
                while True:
                    await asyncio.to_thread(svc.tick)
                    await asyncio.sleep(config.scheduler_interval_s)
            task = asyncio.create_task(loop())
        yield
        if task:
            task.cancel()

    app = FastAPI(title="CorneaScope MVP API", version=__version__, lifespan=lifespan,
                  docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
    app.state.svc = svc

    # ------------------------------------------------------------------ middleware & errors
    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS") and request.url.path.startswith("/api/") \
                and request.url.path != "/api/ingest/readings" and request.headers.get("x-cs-request") != "1":
            return JSONResponse({"detail": "Missing X-CS-Request header"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        ref = secrets.token_hex(4)
        log.exception("unhandled error ref=%s path=%s", ref, request.url.path)
        return JSONResponse({"detail": f"Internal error (reference {ref}). Details are in the server log."}, status_code=500)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError):
        problems = [f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()]
        return JSONResponse({"detail": "; ".join(problems)[:1000]}, status_code=422)

    for error_type in DOMAIN_ERRORS:
        @app.exception_handler(error_type)
        async def domain(request: Request, exc: Exception):
            return JSONResponse({"detail": str(exc)}, status_code=400)

    # ------------------------------------------------------------------ auth
    def current_user(request: Request) -> dict:
        token = request.cookies.get(COOKIE, "")
        user = resolve_token(svc.db, token) if token else None
        if not user:
            raise HTTPException(401, "Sign in required")
        return user

    def role(minimum: str):
        def dependency(user: dict = Depends(current_user)) -> dict:
            if not has_role(user, minimum):
                raise HTTPException(403, f"Requires the {minimum} role")
            return user
        return dependency

    viewer, operator, admin = role("viewer"), role("operator"), role("admin")

    def include_demo() -> bool:
        return bool(get_section(svc.db, "demo")["show_demo_data"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "notice": MVP_NOTICE, "demo_notice": DEMO_NOTICE,
                "auth_configured": bool(svc.db.scalar("SELECT COUNT(*) FROM users WHERE active = 1")),
                "auth_problems": svc.user_problems, "model_state": svc.model.state, "time_utc": utcnow()}

    @app.post("/api/auth/login")
    def do_login(body: LoginIn, request: Request, response: Response):
        key = f"{body.username}|{request.client.host if request.client else ''}"
        if svc.throttle.blocked(key):
            raise HTTPException(429, "Too many failed attempts; wait a few minutes")
        try:
            session = login(svc.db, body.username, body.password, config.session_hours)
        except AuthError:
            svc.throttle.fail(key)
            svc.db.audit(body.username[:80], "auth.login_failed", "user", body.username[:80])
            raise HTTPException(401, "Invalid username or password") from None
        svc.throttle.reset(key)
        response.set_cookie(COOKIE, session["token"], httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", max_age=int(config.session_hours * 3600), path="/")
        return {"username": session["username"], "role": session["role"], "expires_utc": session["expires_utc"]}

    @app.post("/api/auth/logout")
    def do_logout(request: Request, response: Response):
        token = request.cookies.get(COOKIE)
        if token:
            logout(svc.db, token)
        response.delete_cookie(COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/auth/me")
    def me(user: dict = Depends(current_user)):
        return user

    # ------------------------------------------------------------------ dashboard
    @app.get("/api/dashboard")
    def dashboard(user: dict = Depends(viewer)):
        demo_ok = include_demo()
        dflt = "" if demo_ok else " AND is_demo = 0"
        units = storage.list_units(svc.db, demo_ok)
        items = inventory.search(svc.db, include_demo=demo_ok)
        terminal = get_section(svc.db, "inventory")["terminal_statuses"]
        overdue = [i for i in items if i["review_overdue"] or i["deadline_state"] == "missed"]
        since = rules.fmt_utc(rules.now_utc() - timedelta(hours=24))
        trends = {}
        for u in units:
            rows = svc.db.query("SELECT recorded_utc, temperature_c, source FROM readings WHERE unit_id = ? AND recorded_utc >= ? "
                                "AND sensor_status = 'ok' ORDER BY recorded_utc", (u["id"], since))
            step = max(1, len(rows) // 150)
            trends[u["unit_code"]] = rows[::step] + ([rows[-1]] if rows and (len(rows) - 1) % step else [])
        last_update = svc.db.scalar(f"SELECT MAX(recorded_utc) FROM readings WHERE 1=1{dflt}")
        return {
            "counts": {
                "units": len(units), "units_demo": sum(1 for u in units if u["is_demo"]),
                "corneas": sum(1 for i in items if i["category"] == "cornea" and i["status"] not in terminal),
                "other_items": sum(1 for i in items if i["category"] != "cornea" and i["status"] not in terminal),
                "active_alerts": svc.db.scalar(f"SELECT COUNT(*) FROM alerts WHERE status <> 'resolved'{dflt}"),
                "critical_alerts": svc.db.scalar(f"SELECT COUNT(*) FROM alerts WHERE status <> 'resolved' AND severity='critical'{dflt}"),
                "overdue_checks": len(overdue),
                "status": {s: sum(1 for u in units if u["status"] == s) for s in ("normal", "warning", "critical", "unknown")},
            },
            "last_reading_utc": last_update, "units": units, "trends": trends,
            "recent_alerts": svc.db.query(f"SELECT * FROM alerts WHERE 1=1{dflt} ORDER BY last_triggered_utc DESC LIMIT 8"),
            "recent_actions": svc.db.query(f"SELECT * FROM audit_log WHERE action NOT LIKE 'auth.%'{dflt} ORDER BY id DESC LIMIT 12"),
            "demo_visible": demo_ok, "demo_present": any(u["is_demo"] for u in units),
            "simulator_enabled": get_section(svc.db, "demo")["simulator_enabled"],
            "scheduler": svc.scheduler_last,
        }

    # ------------------------------------------------------------------ storage units
    @app.get("/api/units")
    def units_list(user: dict = Depends(viewer)):
        return storage.list_units(svc.db, include_demo())

    @app.post("/api/units")
    def unit_create(body: UnitIn, user: dict = Depends(admin)):
        unit = storage.create_unit(svc.db, body.model_dump(exclude_unset=True), user["username"])
        return storage.unit_view(svc.db, unit)

    def _unit_or_404(unit_id: int) -> dict:
        unit = storage.get_unit(svc.db, unit_id)
        if unit is None:
            raise HTTPException(404, "Storage unit not found")
        return unit

    @app.get("/api/units/{unit_id}")
    def unit_get(unit_id: int, user: dict = Depends(viewer)):
        return storage.unit_view(svc.db, _unit_or_404(unit_id))

    @app.patch("/api/units/{unit_id}")
    def unit_update(unit_id: int, body: UnitIn, user: dict = Depends(admin)):
        _unit_or_404(unit_id)
        unit = storage.update_unit(svc.db, unit_id, body.model_dump(exclude_unset=True), user["username"], svc.notifier)
        return storage.unit_view(svc.db, unit)

    @app.get("/api/units/{unit_id}/readings")
    def unit_readings(unit_id: int, hours: float = Query(24, gt=0, le=24 * 90), user: dict = Depends(viewer)):
        _unit_or_404(unit_id)
        return storage.readings(svc.db, unit_id, hours)

    @app.post("/api/units/{unit_id}/readings")
    def unit_add_reading(unit_id: int, body: ReadingIn, user: dict = Depends(operator)):
        _unit_or_404(unit_id)
        return storage.add_reading(svc.db, svc.notifier, unit_id, source="manual", actor=user["username"],
                                   **body.model_dump())

    @app.post("/api/units/{unit_id}/readings/import")
    async def unit_import(unit_id: int, file: UploadFile = File(...), user: dict = Depends(operator)):
        _unit_or_404(unit_id)
        content = await file.read(5 * 1024 * 1024 + 1)
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(413, "CSV larger than 5 MB")
        return await asyncio.to_thread(storage.import_csv, svc.db, svc.notifier, unit_id, content, user["username"])

    @app.get("/api/units/{unit_id}/alerts")
    def unit_alerts(unit_id: int, user: dict = Depends(viewer)):
        _unit_or_404(unit_id)
        return svc.db.query("SELECT * FROM alerts WHERE unit_id = ? ORDER BY id DESC LIMIT 200", (unit_id,))

    @app.post("/api/units/{unit_id}/sensor-key")
    def unit_sensor_key(unit_id: int, user: dict = Depends(admin)):
        _unit_or_404(unit_id)
        return {"sensor_key": storage.rotate_sensor_key(svc.db, unit_id, user["username"]),
                "note": "Shown once. Store it in the sensor gateway configuration, not in source code."}

    @app.post("/api/ingest/readings")
    def sensor_ingest(body: SensorReadingIn, x_sensor_key: str = Header("", max_length=200)):
        if not get_section(svc.db, "sensor")["ingest_enabled"]:
            raise HTTPException(503, "Sensor ingest is disabled in settings")
        unit = svc.db.one("SELECT * FROM storage_units WHERE unit_code = ?", (body.unit_code,))
        if not unit or not unit["sensor_key_hash"] or not x_sensor_key or \
                not secrets.compare_digest(sensor_key_hash(x_sensor_key), unit["sensor_key_hash"]):
            raise HTTPException(401, "Unknown unit or invalid sensor key")
        data = body.model_dump()
        data.pop("unit_code")
        result = storage.add_reading(svc.db, svc.notifier, unit["id"], source="sensor", actor=f"sensor:{unit['unit_code']}", **data)
        return {"reading_id": result["reading"]["id"], "alert_actions": result["alert_actions"]}

    # ------------------------------------------------------------------ inventory
    @app.get("/api/inventory")
    def inv_list(q: str = Query("", max_length=100), category: str = "", status: str = "", unit_id: int | None = None,
                 user: dict = Depends(viewer)):
        return inventory.search(svc.db, q, category, status, unit_id, include_demo())

    @app.get("/api/inventory/export.csv")
    def inv_export(q: str = Query("", max_length=100), category: str = "", status: str = "", unit_id: int | None = None,
                   user: dict = Depends(viewer)):
        rows = inventory.search(svc.db, q, category, status, unit_id, include_demo(), limit=100000)
        svc.db.audit(user["username"], "inventory.export", "inventory_item", "", {"rows": len(rows)})
        return _csv_response(inventory.to_csv(rows), "inventory_export.csv")

    @app.post("/api/inventory")
    def inv_create(body: ItemIn, user: dict = Depends(operator)):
        return inventory.create(svc.db, svc.notifier, body.model_dump(exclude_unset=True), user["username"])

    @app.get("/api/inventory/{item_id}")
    def inv_get(item_id: int, user: dict = Depends(viewer)):
        item = inventory.get(svc.db, item_id)
        if item is None:
            raise HTTPException(404, "Item not found")
        return {**item, "history": inventory.history(svc.db, item_id),
                "alerts": svc.db.query("SELECT * FROM alerts WHERE item_id = ? ORDER BY id DESC", (item_id,))}

    @app.patch("/api/inventory/{item_id}")
    def inv_update(item_id: int, body: ItemIn, user: dict = Depends(operator)):
        if inventory.get(svc.db, item_id) is None:
            raise HTTPException(404, "Item not found")
        return inventory.update(svc.db, svc.notifier, item_id, body.model_dump(exclude_unset=True), user["username"])

    # ------------------------------------------------------------------ alerts & notifications
    def _alert_where(status: str, alias: str = "") -> str:
        where = {"active": f"{alias}status <> 'resolved'", "resolved": f"{alias}status = 'resolved'"}.get(status, "1=1")
        return where + ("" if include_demo() else f" AND {alias}is_demo = 0")

    @app.get("/api/alerts")
    def alerts_list(status: str = "active", user: dict = Depends(viewer)):
        return svc.db.query(
            "SELECT a.*, u.unit_code, i.item_code FROM alerts a LEFT JOIN storage_units u ON u.id = a.unit_id "
            f"LEFT JOIN inventory_items i ON i.id = a.item_id WHERE {_alert_where(status, 'a.')} "
            "ORDER BY CASE a.status WHEN 'resolved' THEN 1 ELSE 0 END, "
            "CASE a.severity WHEN 'critical' THEN 0 WHEN 'warning' THEN 1 ELSE 2 END, a.last_triggered_utc DESC LIMIT 500")

    @app.get("/api/alerts/feed")
    def alerts_feed(after_id: int = 0, user: dict = Depends(viewer)):
        latest = svc.db.scalar("SELECT COALESCE(MAX(id), 0) FROM alerts")
        rows = svc.db.query(f"SELECT id, severity, title, message, is_demo FROM alerts WHERE id > ? AND {_alert_where('all')} "
                            "ORDER BY id LIMIT 20", (after_id,))
        return {"latest_id": latest, "new": rows if after_id else [],
                "active": svc.db.scalar(f"SELECT COUNT(*) FROM alerts WHERE {_alert_where('active')}"),
                "browser_enabled": get_section(svc.db, "notifications")["browser_enabled"]}

    @app.get("/api/alerts/{alert_id}")
    def alert_get(alert_id: int, user: dict = Depends(viewer)):
        alert = alert_engine.get_alert(svc.db, alert_id)
        if alert is None:
            raise HTTPException(404, "Alert not found")
        context = []
        if alert["unit_id"]:
            start = rules.parse_utc(alert["event_utc"]) - timedelta(hours=2)
            context = svc.db.query("SELECT * FROM readings WHERE unit_id = ? AND recorded_utc >= ? ORDER BY recorded_utc DESC LIMIT 30",
                                   (alert["unit_id"], rules.fmt_utc(start)))
        unit = storage.get_unit(svc.db, alert["unit_id"]) if alert["unit_id"] else None
        item = inventory.get(svc.db, alert["item_id"]) if alert["item_id"] else None
        return {**alert, "events": svc.db.query("SELECT * FROM alert_events WHERE alert_id = ? ORDER BY id", (alert_id,)),
                "notifications": svc.db.query("SELECT * FROM notifications WHERE alert_id = ? ORDER BY id", (alert_id,)),
                "readings": context, "unit": storage._public(unit) if unit else None, "item": item}

    @app.post("/api/alerts/{alert_id}/action")
    def alert_action(alert_id: int, body: AlertActionIn, user: dict = Depends(operator)):
        return alert_engine.act(svc.db, alert_id, body.action, user["username"], body.note, body.assignee)

    @app.get("/api/notifications")
    def notifications(user: dict = Depends(viewer)):
        return svc.db.query("SELECT n.*, a.title FROM notifications n LEFT JOIN alerts a ON a.id = n.alert_id ORDER BY n.id DESC LIMIT 200")

    @app.post("/api/notifications/{notification_id}/retry")
    def notification_retry(notification_id: int, user: dict = Depends(admin)):
        svc.notifier.retry(notification_id)
        svc.db.audit(user["username"], "notification.retry", "notification", notification_id)
        return {"ok": True}

    # ------------------------------------------------------------------ demo
    @app.post("/api/demo/seed")
    def demo_seed(user: dict = Depends(admin)):
        return demo.seed(svc.db, svc.notifier, user["username"])

    @app.post("/api/demo/reset")
    def demo_reset(user: dict = Depends(admin)):
        return demo.reset(svc.db, user["username"])

    @app.post("/api/demo/scenario")
    def demo_scenario(body: ScenarioIn, user: dict = Depends(operator)):
        return demo.trigger_scenario(svc.db, svc.notifier, body.unit_id, body.scenario, user["username"])

    # ------------------------------------------------------------------ AI
    @app.get("/api/ai/status")
    def ai_status(user: dict = Depends(viewer)):
        return svc.model.status()

    @app.post("/api/ai/load")
    async def ai_load(user: dict = Depends(operator)):
        await asyncio.to_thread(svc.model.load)
        return svc.model.status()

    @app.get("/api/ai/samples")
    def ai_samples(user: dict = Depends(viewer)):
        return svc.model.samples()

    @app.get("/api/ai/samples/{name}/image")
    def ai_sample_image(name: str, user: dict = Depends(viewer)):
        try:
            return FileResponse(svc.model.sample_path(name))
        except (FileNotFoundError, ModelUnavailable):
            raise HTTPException(404, "Sample not found") from None

    def _predict(fn, *args):
        try:
            return fn(*args)
        except ModelUnavailable as exc:
            raise HTTPException(503, f"Model unavailable: {exc}") from None
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from None

    @app.post("/api/ai/predict")
    async def ai_predict(files: list[UploadFile] = File(...), user: dict = Depends(operator)):
        limit = config.max_upload_mb * 1024 * 1024
        payload = []
        for f in files[: config.max_batch_images + 1]:
            data = await f.read(limit + 1)
            payload.append((f.filename or "upload", data))
        return await asyncio.to_thread(_predict, svc.model.predict_uploads, svc.db, payload, user["username"])

    @app.post("/api/ai/predict-folder")
    async def ai_predict_folder(body: FolderIn, user: dict = Depends(operator)):
        return await asyncio.to_thread(_predict, svc.model.predict_folder, svc.db, body.folder, user["username"])

    @app.post("/api/ai/predict-samples")
    async def ai_predict_samples(body: SamplesIn, user: dict = Depends(operator)):
        try:
            return await asyncio.to_thread(_predict, svc.model.predict_samples, svc.db, body.names, user["username"])
        except FileNotFoundError:
            raise HTTPException(404, "Unknown sample image") from None

    @app.get("/api/ai/history")
    def ai_history(limit: int = Query(100, gt=0, le=1000), user: dict = Depends(viewer)):
        rows = svc.db.query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["probabilities"] = json.loads(r["probabilities"])
        return rows

    # ------------------------------------------------------------------ results
    @app.get("/api/results")
    def results(user: dict = Depends(viewer)):
        return benchmark_payload(config)

    @app.get("/api/results/files/{name}")
    def results_file(name: str, user: dict = Depends(viewer)):
        try:
            path = report_file(config, name)
        except FileNotFoundError:
            raise HTTPException(404, "Report file not found") from None
        inline = path.suffix.lower() in (".png", ".md", ".txt", ".csv", ".json")
        return FileResponse(path, filename=name, content_disposition_type="inline" if inline else "attachment")

    # ------------------------------------------------------------------ severity workspace
    @app.get("/api/severity/model")
    def severity_model(user: dict = Depends(viewer)):
        return svc.severity.model_gate()

    @app.post("/api/severity/predict")
    def severity_predict(user: dict = Depends(operator)):
        gate = svc.severity.model_gate()
        if not gate["available"]:
            raise HTTPException(409, SEVERITY_UNAVAILABLE)
        raise HTTPException(501, "A validated severity model was found; wire-up must be verified before predictions are served.")

    @app.get("/api/severity/images")
    def severity_images(marker: str = "", source: str = "", q: str = Query("", max_length=100), user: dict = Depends(viewer)):
        return svc.severity.list_images(svc.db, marker, source, q)

    @app.get("/api/severity/images/{ref}/thumb")
    def severity_thumb(ref: str, size: int = 320, user: dict = Depends(viewer)):
        try:
            path = svc.severity.thumbnail(ref, size)
        except AnnotationError:
            raise HTTPException(404, "Unknown image") from None
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/severity/annotations")
    def severity_annotations(marker: str = "", user: dict = Depends(viewer)):
        if marker:
            return svc.db.query("SELECT * FROM severity_annotations WHERE marker = ? ORDER BY id DESC", (marker,))
        return svc.db.query("SELECT * FROM severity_annotations ORDER BY id DESC")

    @app.post("/api/severity/annotations")
    def severity_create(body: AnnotationIn, user: dict = Depends(operator)):
        return svc.severity.create(svc.db, body.model_dump(exclude_unset=True), user["username"])

    @app.patch("/api/severity/annotations/{ann_id}")
    def severity_update(ann_id: int, body: AnnotationIn, user: dict = Depends(operator)):
        return svc.severity.update(svc.db, ann_id, body.model_dump(exclude_unset=True), user["username"])

    @app.delete("/api/severity/annotations/{ann_id}")
    def severity_delete(ann_id: int, user: dict = Depends(operator)):
        svc.severity.delete(svc.db, ann_id, user["username"])
        return {"ok": True}

    @app.get("/api/severity/readiness")
    def severity_readiness(marker: str = "PAMR", user: dict = Depends(viewer)):
        return svc.severity.readiness(svc.db, marker)

    @app.get("/api/severity/export.csv")
    def severity_export(marker: str = "PAMR", user: dict = Depends(operator)):
        name, content = svc.severity.export_csv(svc.db, marker, user["username"])
        return _csv_response(content, name)

    # ------------------------------------------------------------------ Nucleus module (independent of PAMR)
    nuc = svc.nucleus

    def _nuc(fn, *args):
        try:
            return fn(*args)
        except NucleusUnavailable as exc:
            raise HTTPException(503, f"Nucleus model unavailable: {exc}") from None

    @app.get("/api/nucleus/overview")
    def nucleus_overview(user: dict = Depends(viewer)):
        return nuc.overview(svc.db)

    @app.get("/api/nucleus/images")
    def nucleus_images(scope: str = "primary", condition: str = "", q: str = Query("", max_length=100), user: dict = Depends(viewer)):
        return nuc.images(scope, condition, q)

    @app.get("/api/nucleus/duplicates")
    def nucleus_duplicates(user: dict = Depends(viewer)):
        return nuc.duplicate_pairs()

    @app.get("/api/nucleus/images/{image_id}/thumb")
    def nucleus_thumb(image_id: str, size: int = 320, user: dict = Depends(viewer)):
        try:
            return FileResponse(nuc.image_thumb(image_id, size), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})
        except NucleusError:
            raise HTTPException(404, "Unknown image") from None

    @app.get("/api/nucleus/images/{image_id}/original")
    def nucleus_original(image_id: str, user: dict = Depends(viewer)):
        try:
            return FileResponse(nuc.image_original(image_id))
        except NucleusError:
            raise HTTPException(404, "Unknown image") from None

    @app.get("/api/nucleus/images/{image_id}/preprocessing.png")
    def nucleus_preprocessing(image_id: str, user: dict = Depends(viewer)):
        try:
            return Response(nuc.preprocessing_preview(image_id), media_type="image/png")
        except NucleusError:
            raise HTTPException(404, "Unknown image") from None

    @app.get("/api/nucleus/augmentation")
    def nucleus_augmentation(user: dict = Depends(viewer)):
        return nuc.augmentation()

    @app.get("/api/nucleus/augmentation/{index}/thumb")
    def nucleus_aug_thumb(index: int, size: int = 240, user: dict = Depends(viewer)):
        try:
            return FileResponse(nuc.augmented_thumb(index, size), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})
        except NucleusError:
            raise HTTPException(404, "Unknown augmented image") from None

    @app.get("/api/nucleus/results")
    def nucleus_results(user: dict = Depends(viewer)):
        return nuc.results()

    @app.get("/api/nucleus/files/{name}")
    def nucleus_file(name: str, user: dict = Depends(viewer)):
        try:
            path = nuc.report_file(name)
        except FileNotFoundError:
            raise HTTPException(404, "Report file not found") from None
        inline = path.suffix.lower() in (".png", ".jpg", ".md", ".csv", ".json")
        return FileResponse(path, filename=name, content_disposition_type="inline" if inline else "attachment")

    @app.get("/api/nucleus/model")
    def nucleus_model(user: dict = Depends(viewer)):
        return nuc.status()

    @app.post("/api/nucleus/model/load")
    async def nucleus_model_load(user: dict = Depends(operator)):
        await asyncio.to_thread(nuc.load)
        return nuc.status()

    @app.post("/api/nucleus/predict")
    async def nucleus_predict(files: list[UploadFile] = File(...), user: dict = Depends(operator)):
        limit = config.max_upload_mb * 1024 * 1024
        payload = [((f.filename or "upload"), await f.read(limit + 1)) for f in files[: config.max_batch_images + 1]]
        return await asyncio.to_thread(_nuc, nuc.predict_uploads, svc.db, payload, user["username"])

    @app.post("/api/nucleus/predict-dataset")
    async def nucleus_predict_dataset(body: dict[str, Any], user: dict = Depends(operator)):
        ids = body.get("image_ids") or []
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise HTTPException(422, "image_ids must be a list of strings")
        return await asyncio.to_thread(_nuc, nuc.predict_dataset, svc.db, ids, user["username"])

    @app.post("/api/nucleus/severity/predict")
    async def nucleus_severity_predict(files: list[UploadFile] | None = File(None), user: dict = Depends(operator)):
        # Served ONLY by a bundle whose manifest declares task_id == "severity" with the ordered four classes.
        if not nuc.status()["severity_available"]:
            raise HTTPException(409, "Four-class Nucleus severity prediction is unavailable: no expert-verified severity labels exist "
                                     "and no validated severity model has been exported.")
        if not files:
            raise HTTPException(422, "Upload at least one image")
        limit = config.max_upload_mb * 1024 * 1024
        payload = [((f.filename or "upload"), await f.read(limit + 1)) for f in files[: config.max_batch_images + 1]]
        return await asyncio.to_thread(_nuc, nuc.predict_uploads, svc.db, payload, user["username"])

    @app.post("/api/nucleus/severity/provisional")
    async def nucleus_severity_provisional(files: list[UploadFile] | None = File(None), pixel_size_um: float | None = None,
                                           user: dict = Depends(operator)):
        # Research-derived PROVISIONAL four-class grading from measured nuclear features; always CONTROL/MILD/MODERATE/
        # SEVERE or INSUFFICIENT_EVIDENCE, never condition labels. Validated severity stays on /api/nucleus/severity/predict.
        if not files:
            raise HTTPException(422, "Upload at least one image")
        if pixel_size_um is not None and not (0.01 <= pixel_size_um <= 10):
            raise HTTPException(422, "pixel_size_um must be between 0.01 and 10")
        limit = config.max_upload_mb * 1024 * 1024
        payload = [((f.filename or "upload"), await f.read(limit + 1)) for f in files[: config.max_batch_images + 1]]
        return await asyncio.to_thread(_nuc, nuc.provisional_severity, svc.db, payload, user["username"], pixel_size_um)

    @app.get("/api/nucleus/severity/ai/model")
    def nucleus_severity_ai_model(user: dict = Depends(viewer)):
        return nuc.ai_status()

    @app.get("/api/nucleus/severity/ai/demo")
    def nucleus_severity_ai_demo(user: dict = Depends(viewer)):
        return nuc.ai_demo()

    @app.get("/api/nucleus/severity/ai/demo/{index}")
    def nucleus_severity_ai_demo_file(index: int, user: dict = Depends(viewer)):
        try:
            return FileResponse(nuc.ai_demo_file(index), media_type="image/jpeg")
        except NucleusError as exc:
            raise HTTPException(404, str(exc)) from None

    @app.post("/api/nucleus/severity/ai")
    async def nucleus_severity_ai(files: list[UploadFile] | None = File(None), user: dict = Depends(operator)):
        # Four-class AI severity model trained on the synthetic damage benchmark (exports/nucleus_severity_ai).
        if not nuc.ai_status()["available"]:
            raise HTTPException(409, "AI severity model is not installed (exports/nucleus_severity_ai)")
        if not files:
            raise HTTPException(422, "Upload at least one image")
        limit = config.max_upload_mb * 1024 * 1024
        payload = [((f.filename or "upload"), await f.read(limit + 1)) for f in files[: config.max_batch_images + 1]]
        return await asyncio.to_thread(_nuc, nuc.ai_severity, svc.db, payload, user["username"])

    @app.get("/api/nucleus/pipeline")
    def nucleus_pipeline(user: dict = Depends(viewer)):
        return nuc.pipeline_status(svc.db)

    @app.get("/api/nucleus/report.md")
    def nucleus_report_md(user: dict = Depends(viewer)):
        return Response(nuc.analysis_report(svc.db), media_type="text/markdown",
                        headers={"Content-Disposition": 'attachment; filename="nucleus_analysis_report.md"'})

    @app.get("/api/nucleus/history")
    def nucleus_history(limit: int = Query(100, gt=0, le=1000), user: dict = Depends(viewer)):
        rows = svc.db.query("SELECT * FROM nucleus_predictions ORDER BY id DESC LIMIT ?", (limit,))
        for r in rows:
            r["probabilities"] = json.loads(r["probabilities"])
        return rows

    @app.get("/api/nucleus/annotations")
    def nucleus_annotations(user: dict = Depends(viewer)):
        return nuc.annotations(svc.db)

    @app.post("/api/nucleus/annotations")
    def nucleus_annotate(body: dict[str, Any], user: dict = Depends(operator)):
        return nuc.annotate(svc.db, body, user["username"])

    @app.delete("/api/nucleus/annotations/{image_id}")
    def nucleus_annotation_delete(image_id: str, user: dict = Depends(operator)):
        nuc.delete_annotation(svc.db, image_id, user["username"])
        return {"ok": True}

    @app.get("/api/nucleus/readiness")
    def nucleus_readiness(user: dict = Depends(viewer)):
        return nuc.readiness(svc.db)

    @app.get("/api/nucleus/labels/export.csv")
    def nucleus_labels_export(user: dict = Depends(operator)):
        name, content = nuc.export_labels(svc.db, user["username"])
        return _csv_response(content, name)

    @app.get("/api/reports/nucleus_predictions.csv")
    def report_nucleus_predictions(user: dict = Depends(viewer)):
        return _rows_csv(svc.db.query("SELECT batch_id, input_name, sha256, predicted_class, probabilities, confidence, uncertainty, warnings, "
                                      "model_version, task, actor, created_utc FROM nucleus_predictions ORDER BY id"), "nucleus_predictions.csv")

    # ------------------------------------------------------------------ reports
    def _csv_response(content: str, filename: str) -> Response:
        return Response(content, media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    def _rows_csv(rows: list[dict], filename: str) -> Response:
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return _csv_response(buf.getvalue(), filename)

    @app.get("/api/reports/readings.csv")
    def report_readings(unit_id: int | None = None, demo_only: bool = False, user: dict = Depends(viewer)):
        sql = ("SELECT u.unit_code, r.recorded_utc, r.temperature_c, r.sensor_status, r.error_code, r.door_open, r.source, "
               "r.is_demo, r.entered_by, r.import_batch, r.note FROM readings r JOIN storage_units u ON u.id = r.unit_id WHERE r.is_demo = ?")
        params: list[Any] = [1 if demo_only else 0]
        if unit_id:
            sql += " AND r.unit_id = ?"; params.append(unit_id)
        rows = svc.db.query(sql + " ORDER BY u.unit_code, r.recorded_utc", params)
        svc.db.audit(user["username"], "report.export", "readings", unit_id or "", {"rows": len(rows), "demo": demo_only})
        return _rows_csv(rows, "demo_readings.csv" if demo_only else "readings.csv")

    @app.get("/api/reports/alerts.csv")
    def report_alerts(user: dict = Depends(viewer)):
        rows = svc.db.query("SELECT a.id, a.rule, a.severity, a.status, a.title, a.threshold_text, a.current_value, a.previous_value, "
                            "a.event_utc, a.last_triggered_utc, a.occurrences, a.suppressed_repeats, a.condition_active, a.recovered_utc, "
                            "a.acknowledged_by, a.acknowledged_utc, a.assigned_to, a.resolution, a.resolved_by, a.resolved_utc, a.is_demo "
                            "FROM alerts a ORDER BY a.id")
        return _rows_csv(rows, "alerts.csv")

    @app.get("/api/reports/audit.csv")
    def report_audit(user: dict = Depends(admin)):
        return _rows_csv(svc.db.query("SELECT * FROM audit_log ORDER BY id"), "audit_log.csv")

    @app.get("/api/reports/predictions.csv")
    def report_predictions(user: dict = Depends(viewer)):
        rows = svc.db.query("SELECT batch_id, input_name, sha256, origin, predicted_group, probabilities, runtime_ms, model_id, actor, "
                            "created_utc FROM predictions ORDER BY id")
        for r in rows:
            r["notice"] = SOURCE_GROUP_NOTICE
        return _rows_csv(rows, "source_group_predictions.csv")

    @app.get("/api/reports/notifications.csv")
    def report_notifications(user: dict = Depends(viewer)):
        return _rows_csv(svc.db.query("SELECT * FROM notifications ORDER BY id"), "notification_log.csv")

    # ------------------------------------------------------------------ settings & audit
    @app.get("/api/settings")
    def settings_get(user: dict = Depends(viewer)):
        return all_settings(svc.db)

    @app.put("/api/settings/{section}")
    def settings_put(section: str, body: dict[str, Any], user: dict = Depends(admin)):
        if section not in SECTIONS:
            raise HTTPException(404, "Unknown settings section")
        return update_section(svc.db, section, body, user["username"])

    @app.get("/api/audit")
    def audit(limit: int = Query(200, gt=0, le=2000), entity: str = "", action: str = "", user: dict = Depends(viewer)):
        clauses, params = [], []
        if entity:
            clauses.append("entity = ?"); params.append(entity)
        if action:
            clauses.append("action LIKE ?"); params.append(f"{action}%")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return svc.db.query(f"SELECT * FROM audit_log {where} ORDER BY id DESC LIMIT ?", [*params, limit])

    @app.get("/api/system")
    def system(user: dict = Depends(viewer)):
        return {
            "version": __version__, "notice": MVP_NOTICE,
            "smtp_configured": config.smtp_configured, "scheduler": {**svc.scheduler_last, "interval_s": config.scheduler_interval_s,
                                                                      "enabled": config.scheduler_enabled},
            "model_state": svc.model.state, "users": svc.db.query("SELECT username, role, source, active FROM users ORDER BY role"),
            "auth_problems": svc.user_problems,
            "channels": {"inapp": "implemented", "browser": "implemented (while the app is open and permission granted)",
                         "email": "implemented (SMTP via environment)" if config.smtp_configured else "implemented, not configured",
                         "sms": "not implemented", "web_push_closed_app": "not implemented",
                         "hospital_alerting": "not implemented"},
            "sensor_contract": SENSOR_CONTRACT,
        }

    # ------------------------------------------------------------------ static PWA
    dist = config.frontend_dist

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Not found")
        if not dist.is_dir():
            return PlainTextResponse("Frontend not built. Run: cd webapp/frontend && npm install && npm run build", status_code=503)
        target = (dist / path).resolve()
        if path and dist.resolve() in target.parents and target.is_file():
            headers = {"Cache-Control": "no-cache"} if target.name in ("sw.js", "manifest.webmanifest", "index.html") else \
                {"Cache-Control": "public, max-age=31536000, immutable"} if "/assets/" in target.as_posix() else {}
            return FileResponse(target, headers=headers)
        return FileResponse(dist / "index.html", headers={"Cache-Control": "no-cache"})

    return app


SENSOR_CONTRACT = {
    "endpoint": "POST /api/ingest/readings",
    "auth": "Header X-Sensor-Key: <per-unit key generated by an admin on the Storage page>",
    "body": {"unit_code": "string (required)", "temperature_c": "number, °C (required when sensor_status='ok')",
             "recorded_utc": "ISO-8601 UTC timestamp from the sensor (optional; server time if omitted)",
             "sensor_status": "'ok' | 'error'", "error_code": "string (when sensor_status='error')",
             "door_open": "true/false — only if the hardware actually reports it; omit otherwise", "note": "string"},
    "behaviour": "Each reading is stored with source='sensor' and evaluated immediately against the unit's configured limits.",
    "status": "Contract implemented and tested with HTTP clients; no physical sensor hardware has been integrated or tested.",
}

