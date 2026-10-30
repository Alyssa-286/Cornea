"""Storage units and temperature readings (manual, CSV import, demo simulator, sensor adapter).

Every reading records its source. Simulator readings can only be written to DEMO units, and
DEMO readings can only be written to DEMO units (schema-level trigger as a second guard).
Each accepted reading is evaluated immediately by the alert engine.
"""

from __future__ import annotations

import csv
import io
import re
import secrets
from datetime import datetime, timedelta
from typing import Any

from . import alerts, rules
from .db import Database, utcnow
from .settings_store import get_section

UNIT_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,31}$")
UNIT_FIELDS = ("unit_code", "name", "category", "location", "storage_type", "lower_limit_c", "upper_limit_c",
               "warn_low_c", "warn_high_c", "excursion_minutes", "expected_interval_min", "protocol_ref",
               "limits_note", "door_monitoring", "notes", "active")
SOURCES = ("manual", "csv", "simulator", "sensor")
MAX_CSV_ROWS = 20000


class StorageError(ValueError):
    pass


def _clean_text(value: Any, name: str, limit: int = 200) -> str:
    text = "" if value is None else str(value).strip()
    if len(text) > limit:
        raise StorageError(f"{name} must be at most {limit} characters")
    return text


def _opt_float(value: Any, name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise StorageError(f"{name} must be a number") from None


def validate_unit(data: dict[str, Any], *, partial: bool = False, existing: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in UNIT_FIELDS:
        if key not in data:
            continue
        value = data[key]
        if key == "unit_code":
            value = _clean_text(value, key, 32)
            if not UNIT_CODE_RE.match(value):
                raise StorageError("unit_code must be 2–32 characters: letters, digits, '.', '_' or '-'")
        elif key in ("lower_limit_c", "upper_limit_c", "warn_low_c", "warn_high_c", "excursion_minutes"):
            value = _opt_float(value, key)
        elif key == "expected_interval_min":
            value = _opt_float(value, key)
            if value is None or not 0.5 <= value <= 10080:
                raise StorageError("expected_interval_min must be between 0.5 and 10080 minutes")
        elif key in ("door_monitoring", "active"):
            value = 1 if value else 0
        else:
            value = _clean_text(value, key, 2000 if key == "notes" else 200)
        out[key] = value
    if not partial:
        for required in ("unit_code", "name"):
            if not out.get(required):
                raise StorageError(f"{required} is required")
    merged = {**(existing or {}), **out}
    problems = rules.validate_limits(rules.Limits.from_unit(merged))
    if problems:
        raise StorageError("; ".join(problems))
    return out


def create_unit(db: Database, data: dict[str, Any], actor: str, is_demo: bool = False) -> dict[str, Any]:
    values = validate_unit(data)
    values.setdefault("expected_interval_min", get_section(db, "monitoring")["default_interval_min"])
    if db.one("SELECT id FROM storage_units WHERE unit_code = ?", (values["unit_code"],)):
        raise StorageError(f"Unit ID {values['unit_code']} already exists")
    now = utcnow()
    values.update(is_demo=1 if is_demo else 0, created_utc=now, updated_utc=now)
    cols = ", ".join(values)
    cur = db.execute(f"INSERT INTO storage_units({cols}) VALUES({', '.join('?' * len(values))})", list(values.values()))
    unit = get_unit(db, cur.lastrowid)
    db.audit(actor, "unit.create", "storage_unit", unit["id"], _public(unit), is_demo)
    return unit


def update_unit(db: Database, unit_id: int, data: dict[str, Any], actor: str, notifier=None) -> dict[str, Any]:
    unit = get_unit(db, unit_id)
    if unit is None:
        raise StorageError("Storage unit not found")
    values = validate_unit(data, partial=True, existing=unit)
    if "unit_code" in values and values["unit_code"] != unit["unit_code"] and \
            db.one("SELECT id FROM storage_units WHERE unit_code = ?", (values["unit_code"],)):
        raise StorageError(f"Unit ID {values['unit_code']} already exists")
    if not values:
        return unit
    values["updated_utc"] = utcnow()
    db.execute(f"UPDATE storage_units SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", [*values.values(), unit_id])
    after = get_unit(db, unit_id)
    changes = {k: {"before": unit[k], "after": after[k]} for k in values if k != "updated_utc" and unit[k] != after[k]}
    db.audit(actor, "unit.update", "storage_unit", unit_id, changes, bool(unit["is_demo"]))
    alerts.evaluate_unit(db, notifier, unit_id)
    return after


def get_unit(db: Database, unit_id: int) -> dict[str, Any] | None:
    return db.one("SELECT * FROM storage_units WHERE id = ?", (unit_id,))


def _public(unit: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in unit.items() if k != "sensor_key_hash"}
    out["sensor_key_configured"] = bool(unit.get("sensor_key_hash"))
    return out


def latest_reading(db: Database, unit_id: int) -> dict[str, Any] | None:
    return db.one("SELECT * FROM readings WHERE unit_id = ? ORDER BY recorded_utc DESC, id DESC LIMIT 1", (unit_id,))


def unit_view(db: Database, unit: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
    now = now or rules.now_utc()
    stale_factor = get_section(db, "monitoring")["stale_factor"]
    latest = latest_reading(db, unit["id"])
    last_valid = db.one("SELECT recorded_utc, temperature_c, source FROM readings WHERE unit_id = ? AND sensor_status = 'ok' "
                        "ORDER BY recorded_utc DESC, id DESC LIMIT 1", (unit["id"],))
    status = rules.unit_status(unit, latest, stale_factor, now) if unit["active"] else \
        {"status": "unknown", "reason": "Monitoring inactive", "limits_configured": rules.Limits.from_unit(unit).configured,
         "limits_text": rules.Limits.from_unit(unit).describe()}
    active_alerts = db.scalar("SELECT COUNT(*) FROM alerts WHERE unit_id = ? AND scope_type='storage_unit' AND status <> 'resolved'",
                              (unit["id"],))
    sources = [r["source"] for r in db.query("SELECT DISTINCT source FROM readings WHERE unit_id = ?", (unit["id"],))]
    return {**_public(unit), **status, "latest_reading": latest, "last_valid_reading": last_valid,
            "active_alerts": active_alerts, "reading_sources": sources,
            "inventory_count": db.scalar("SELECT COUNT(*) FROM inventory_items WHERE unit_id = ?", (unit["id"],))}


def list_units(db: Database, include_demo: bool = True) -> list[dict[str, Any]]:
    sql = "SELECT * FROM storage_units" + ("" if include_demo else " WHERE is_demo = 0") + " ORDER BY is_demo, unit_code"
    now = rules.now_utc()
    return [unit_view(db, u, now) for u in db.query(sql)]


# ------------------------------------------------------------------ readings

def add_reading(db: Database, notifier, unit_id: int, *, source: str, actor: str, temperature_c: Any = None,
                recorded_utc: str | None = None, sensor_status: str = "ok", error_code: str = "",
                door_open: Any = None, note: str = "", import_batch: str = "", evaluate: bool = True) -> dict[str, Any]:
    unit = get_unit(db, unit_id)
    if unit is None:
        raise StorageError("Storage unit not found")
    if source not in SOURCES:
        raise StorageError(f"Unknown reading source {source!r}")
    if source == "simulator" and not unit["is_demo"]:
        raise StorageError("Simulated readings can only be written to DEMO storage units")
    if not unit["active"]:
        raise StorageError("Storage unit is inactive")
    sensor_status = (sensor_status or "ok").strip().lower()
    if sensor_status not in ("ok", "error"):
        raise StorageError("sensor_status must be 'ok' or 'error'")
    temperature = None
    if sensor_status == "ok":
        try:
            temperature = rules.validate_temperature(temperature_c)
        except ValueError as exc:
            raise StorageError(str(exc)) from None
    elif temperature_c not in (None, ""):
        try:
            temperature = rules.validate_temperature(temperature_c)
        except ValueError:
            temperature = None
    now = rules.now_utc()
    when = rules.parse_utc(recorded_utc) if recorded_utc else now
    if when is None:
        raise StorageError("recorded_utc must be an ISO-8601 timestamp")
    skew = get_section(db, "sensor")["max_future_skew_min"]
    if when > now + timedelta(minutes=skew):
        raise StorageError("Reading timestamp is in the future")
    door = None
    if door_open not in (None, ""):
        if str(door_open).strip().lower() in ("1", "true", "yes", "open"):
            door = 1
        elif str(door_open).strip().lower() in ("0", "false", "no", "closed"):
            door = 0
        else:
            raise StorageError("door_open must be true/false when supplied")
    cur = db.execute(
        "INSERT INTO readings(unit_id, temperature_c, door_open, sensor_status, error_code, source, recorded_utc,"
        " ingested_utc, entered_by, import_batch, note, is_demo) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (unit_id, temperature, door, sensor_status, _clean_text(error_code, "error_code", 80), source,
         rules.fmt_utc(when), utcnow(), actor, import_batch, _clean_text(note, "note", 500), unit["is_demo"]))
    reading = db.one("SELECT * FROM readings WHERE id = ?", (cur.lastrowid,))
    if source in ("manual", "sensor"):
        db.audit(actor, f"reading.{source}", "storage_unit", unit_id,
                 {"reading_id": reading["id"], "temperature_c": temperature, "status": sensor_status,
                  "recorded_utc": reading["recorded_utc"]}, bool(unit["is_demo"]))
    result = {"reading": reading, "alert_actions": []}
    if evaluate:
        result["alert_actions"] = alerts.evaluate_unit(db, notifier, unit_id)
    result["limits_configured"] = rules.Limits.from_unit(unit).configured
    return result


CSV_TIME_KEYS = ("recorded_utc", "timestamp", "time", "datetime")
CSV_TEMP_KEYS = ("temperature_c", "temperature", "temp_c", "temp")


def import_csv(db: Database, notifier, unit_id: int, content: bytes, actor: str) -> dict[str, Any]:
    unit = get_unit(db, unit_id)
    if unit is None:
        raise StorageError("Storage unit not found")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise StorageError("CSV must be UTF-8 encoded") from None
    reader = csv.DictReader(io.StringIO(text))
    headers = [h.strip().lower() for h in (reader.fieldnames or [])]
    time_key = next((k for k in CSV_TIME_KEYS if k in headers), None)
    temp_key = next((k for k in CSV_TEMP_KEYS if k in headers), None)
    if not time_key or not temp_key:
        raise StorageError(f"CSV needs a timestamp column ({'/'.join(CSV_TIME_KEYS)}) and a temperature column ({'/'.join(CSV_TEMP_KEYS)})")
    batch = "csv-" + secrets.token_hex(4)
    accepted, rejected = 0, []
    for line_no, raw in enumerate(reader, start=2):
        if line_no - 1 > MAX_CSV_ROWS:
            rejected.append({"line": line_no, "error": f"row limit {MAX_CSV_ROWS} reached; remaining rows ignored"})
            break
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in raw.items()}
        status = row.get("sensor_status") or row.get("status") or "ok"
        try:
            add_reading(db, notifier, unit_id, source="csv", actor=actor, temperature_c=row.get(temp_key),
                        recorded_utc=row.get(time_key), sensor_status=status, error_code=row.get("error_code", ""),
                        door_open=row.get("door_open"), note=row.get("note", ""), import_batch=batch, evaluate=False)
            accepted += 1
        except StorageError as exc:
            if len(rejected) < 200:
                rejected.append({"line": line_no, "error": str(exc)})
    actions = alerts.evaluate_unit(db, notifier, unit_id) if accepted else []
    db.audit(actor, "reading.csv_import", "storage_unit", unit_id,
             {"batch": batch, "accepted": accepted, "rejected": len(rejected)}, bool(unit["is_demo"]))
    return {"batch": batch, "accepted": accepted, "rejected": rejected, "alert_actions": actions}


def readings(db: Database, unit_id: int, hours: float = 24, limit: int = 2000) -> list[dict[str, Any]]:
    since = rules.fmt_utc(rules.now_utc() - timedelta(hours=hours))
    rows = db.query("SELECT * FROM readings WHERE unit_id = ? AND recorded_utc >= ? ORDER BY recorded_utc DESC, id DESC LIMIT ?",
                    (unit_id, since, limit))
    return list(reversed(rows))


def rotate_sensor_key(db: Database, unit_id: int, actor: str) -> str:
    from .security import new_sensor_key
    unit = get_unit(db, unit_id)
    if unit is None:
        raise StorageError("Storage unit not found")
    key, digest = new_sensor_key()
    db.execute("UPDATE storage_units SET sensor_key_hash = ?, updated_utc = ? WHERE id = ?", (digest, utcnow(), unit_id))
    db.audit(actor, "unit.sensor_key_rotated", "storage_unit", unit_id, {}, bool(unit["is_demo"]))
    return key
