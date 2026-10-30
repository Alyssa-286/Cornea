"""Reading ingestion + sensor source adapters.

Supported MVP sources, kept distinguishable in DB and UI:
- manual entry (operator)
- CSV import of time-stamped readings
- demo simulator (synthetic, clearly marked)
- documented contract for a real sensor adapter (see ``sensor_adapter_contract``)

Never mixes synthetic readings into real history: rows carry is_demo from the unit.
"""

from __future__ import annotations

import csv
import io
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from . import alerts as alerts_mod
from . import thresholds as th
from .config import ServerSettings
from .db import Database, utcnow

READING_SOURCES = ("manual", "csv", "simulator", "sensor_adapter")


class ReadingError(ValueError):
    pass


def _parse_timestamp(raw: str) -> str:
    raw = (raw or "").strip()
    if not raw:
        raise ReadingError("missing timestamp")
    candidates = ["%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M",
                  "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M", "%d/%m/%Y %H:%M:%S", "%Y-%m-%d"]
    for fmt in candidates:
        try:
            dt = datetime.strptime(raw, fmt).replace(tzinfo=timezone.utc)
            return th.format_utc(dt)
        except ValueError:
            continue
    raise ReadingError(f"unrecognised timestamp format: {raw!r}")


def _parse_temperature(raw: str) -> float:
    raw = (raw or "").strip().replace(",", ".")
    try:
        return float(raw)
    except ValueError:
        raise ReadingError(f"temperature is not a number: {raw!r}") from None


def add_reading(db: Database, unit: dict[str, Any], settings: ServerSettings,
                *, source: str, recorded_utc: str, temperature_c: float | None = None,
                humidity_pct: float | None = None, door_open: bool | None = None,
                status: str = "ok", error_code: str = "", notes: str = "",
                is_demo: bool = False, actor: str = "system",
                evaluate: bool = True) -> dict[str, Any]:
    """Validate + insert one reading, immediately evaluate alerts, return the row."""
    if source not in READING_SOURCES:
        raise ReadingError(f"unknown reading source {source!r}")
    recorded = _parse_timestamp(recorded_utc)
    if status == "ok" and temperature_c is None:
        raise ReadingError("a reading needs a temperature value (or status='error').")
    if temperature_c is not None and not -100.0 <= temperature_c <= 200.0:
        raise ReadingError(f"temperature out of plausibility range: {temperature_c}")
    if humidity_pct is not None and not 0.0 <= humidity_pct <= 100.0:
        raise ReadingError(f"humidity out of range: {humidity_pct}")
    row = db.one(
        "SELECT * FROM readings WHERE unit_id=? AND recorded_utc=? AND source=?",
        (unit["id"], recorded, source),
    )
    if row is not None:
        raise ReadingError("a reading from this source already exists at this timestamp (deduplicated).")
    if datetime.now(timezone.utc) < th.parse_utc(recorded):
        raise ReadingError("reading timestamp is in the future.")
    cur = db.execute(
        "INSERT INTO readings(unit_id, temperature_c, humidity_pct, door_open, status, error_code,"
        " source, recorded_utc, ingested_utc, is_demo, notes) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (unit["id"], temperature_c, humidity_pct,
         None if door_open is None else (1 if door_open else 0),
         status, error_code, source, recorded, utcnow(), 1 if is_demo else 0, notes),
    )
    reading_id = cur.lastrowid
    db.audit(actor, "reading.recorded", "reading", reading_id,
             {"unit": unit["unit_key"], "source": source, "temperature_c": temperature_c,
              "recorded_utc": recorded, "demo": is_demo})
    triggered: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    if evaluate:
        _, triggered, recovered = evaluate_unit_now(db, unit, settings)
    return db.one("SELECT * FROM readings WHERE id = ?", (reading_id,))


def evaluate_unit_now(db: Database, unit: dict[str, Any], settings: ServerSettings) -> tuple[dict, list, list]:
    return alerts_mod.evaluate_unit_state(db, unit, settings)


def import_csv(db: Database, unit: dict[str, Any], settings: ServerSettings, content: str,
               *, actor: str = "system", timestamp_field: str = "timestamp",
               temperature_field: str = "temperature_c", source: str = "csv") -> dict[str, Any]:
    """Import time-stamped CSV readings. Returns a summary; partial failures are reported per-row.

    Timestamp and temperature are required; humidity_pct, door_open and status/error are optional.
    """
    reader = csv.DictReader(io.StringIO(content), skipinitialspace=True)
    if not reader.fieldnames:
        raise ReadingError("CSV has no header row.")
    fields = [f.strip() for f in reader.fieldnames]
    missing = [f for f in (timestamp_field, temperature_field) if f not in fields]
    if missing:
        raise ReadingError(f"CSV missing required column(s): {', '.join(missing)}")
    valid, skipped = 0, []
    with db.tx():
        for line, row in enumerate(reader, start=2):
            row = {(k or "").strip(): (v or "").strip() for k, v in row.items() if k is not None}
            try:
                add_reading(
                    db, unit, settings, source=source,
                    recorded_utc=row[timestamp_field],
                    temperature_c=_parse_temperature(row[temperature_field]),
                    humidity_pct=_parse_temperature(row["humidity_pct"]) if row.get("humidity_pct") else None,
                    door_open=({"0": False, "1": True}.get(row.get("door_open", ""))),
                    status=row.get("status", "ok").lower() if row.get("status", "ok").lower() in {"ok", "error"} else "ok",
                    error_code=row.get("error_code", ""), notes=row.get("notes", ""),
                    is_demo=bool(unit.get("is_demo")), actor=actor, evaluate=False,
                )
                valid += 1
            except ReadingError as exc:
                skipped.append({"line": line, "error": str(exc)})
    summary: dict[str, Any] = {"imported": valid, "skipped": skipped}
    if valid:
        summary["unit_status"], triggered, recovered = evaluate_unit_now(db, unit, settings)
        summary["triggered_alerts"] = [a["id"] for a in triggered]
        summary["recovered_alerts"] = [a["id"] for a in recovered]
    db.audit(actor, "readings.csv_imported", "storage_unit", unit["id"], {"imported": valid, "skipped": len(skipped)})
    return summary


def sensor_adapter_contract() -> dict[str, Any]:
    """Documented integration contract for real sensor hardware (not implemented in this MVP)."""
    return {
        "implemented": False,
        "summary": "MVP ships manual CSV sim simulator sources only. A real sensor integrates through this contract.",
        "adapter_interface": {
            "poll(unit) -> {temperature_c, humidity_pct?, door_open?, status: 'ok'|'error', error_code?, recorded_utc}":
                "called every sensor_interval_min by the background scheduler",
            "config_json": "per-unit adapter config stored in sensor_barriers (table misnomer kept for schema stability)",
            "requirements": "return ISO-8601 UTC timestamps; never fabricate values; report status='error' on failure",
        },
        "notes": [
            "The HTTP layer, storage, thresholds, alerting and audit trail are already sensor-agnostic.",
            "Add a SensorAdapter subclass and register it in simulator.py to integrate hardware.",
        ],
    }


SIMULATED_UNITS: dict[str, tuple[Callable[[random.Random], float], dict[str, list[float]]]] = {}


class DemoSimulator:
    """Synthetic demo readings, clearly labelled, only for units with is_demo=1."""

    def __init__(self, seed: int = 20261027):
        self.rng = random.Random(seed)

    def generate(self, unit: dict[str, Any]) -> float:
        rng = self.rng
        lo = unit.get("temp_low_warn")
        hi = unit.get("temp_warn_high")
        base = lo if lo is not None else (unit.get("temp_low_critical") or -70)
        top = hi if hi is not None else (unit.get("temp_high_critical") or -55)
        mid = (base + top) / 2
        spread = max((top - base) / 6.0, 0.5)
        drift = rng.uniform(-spread, spread)
        # occasional excursion or stall for demo realism
        roll = rng.random()
        if roll < 0.02:
            return unit.get("temp_high_critical", top) + rng.uniform(0.5, 3)   # critical excursion
        if roll < 0.06:
            return top + rng.uniform(0.1, 1.5)                                  # warning excursion
        return round(mid + drift, 2)

    def door_state(self) -> bool | None:
        return self.rng.random() < 0.03


def poll_simulator(db: Database, settings: ServerSettings, sim: "DemoSimulator",
                   controller: dict[str, Any] | None = None,
                   sample: Callable[[str], float] | None = None) -> dict[str, Any]:
    """One scheduler tick for all simulator-enabled demo units."""
    made = 0
    for unit in db.query("SELECT * FROM storage_units WHERE is_demo=1 AND simulator_enabled=1"):
        temperature = sample(unit["unit_key"]) if sample else sim.generate(unit)
        add_reading(
            db, unit, settings, source="simulator", recorded_utc=utcnow(),
            temperature_c=temperature, door_open=sim.door_state(),
            is_demo=True, actor="demo_simulator",
        )
        made += 1
    return {"simulated_readings": made, "utc": utcnow()}
