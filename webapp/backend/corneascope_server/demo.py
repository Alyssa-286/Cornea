"""Resettable DEMO dataset and synthetic simulator, isolated from real records.

Everything created here is flagged ``is_demo = 1`` and its codes start with ``DEMO-``. Demo
thresholds come from the ``demo`` settings section and are labelled illustrative. Reset deletes
only demo rows; real units, readings, inventory and alerts are never touched.
"""

from __future__ import annotations

import math
import random
from datetime import timedelta
from typing import Any

from . import alerts, inventory, rules, storage
from .db import Database
from .settings_store import get_section, update_section

DEMO_ACTOR = "demo-seed"


class DemoError(ValueError):
    pass


def _thresholds(db: Database) -> dict[str, Any]:
    t = get_section(db, "demo")["thresholds"]
    return {"lower_limit_c": t["lower_limit_c"], "upper_limit_c": t["upper_limit_c"], "warn_low_c": t["warn_low_c"],
            "warn_high_c": t["warn_high_c"], "excursion_minutes": t["excursion_minutes"],
            "limits_note": t["label"], "protocol_ref": "DEMO settings — not an authorised protocol"}


def _insert_history(db: Database, unit_id: int, points: list[tuple[Any, float]]) -> None:
    rows = [(unit_id, round(t, 2), "ok", "simulator", rules.fmt_utc(when), rules.fmt_utc(when), DEMO_ACTOR, "demo-seed")
            for when, t in points]
    with db.tx() as conn:
        conn.executemany(
            "INSERT INTO readings(unit_id, temperature_c, sensor_status, source, recorded_utc, ingested_utc, entered_by,"
            " import_batch, is_demo) VALUES(?,?,?,?,?,?,?,?,1)", rows)


def seed(db: Database, notifier, actor: str) -> dict[str, Any]:
    if db.scalar("SELECT COUNT(*) FROM storage_units WHERE is_demo = 1"):
        raise DemoError("Demo data already present — reset it first")
    rng = random.Random(42)
    now = rules.now_utc()
    thr = _thresholds(db)
    mid = (thr["warn_low_c"] + thr["warn_high_c"]) / 2
    units = {}

    def unit(code: str, name: str, **kw) -> dict[str, Any]:
        data = {"unit_code": code, "name": name, **kw}
        u = storage.create_unit(db, data, DEMO_ACTOR, is_demo=True)
        units[code] = u
        return u

    a = unit("DEMO-HS-01", "DEMO hypothermic storage fridge A", category="cornea", location="DEMO lab 2.14",
             storage_type="refrigerator", expected_interval_min=5, door_monitoring=1, **thr)
    b = unit("DEMO-HS-02", "DEMO hypothermic storage fridge B", category="cornea", location="DEMO lab 2.14",
             storage_type="refrigerator", expected_interval_min=5, **thr)
    r = unit("DEMO-RG-01", "DEMO reagent fridge", category="reagent", location="DEMO prep room",
             storage_type="refrigerator", expected_interval_min=10, **thr)
    o = unit("DEMO-OC-01", "DEMO organ-culture incubator", category="cornea", location="DEMO culture suite",
             storage_type="incubator", expected_interval_min=10, notes="Limits intentionally left unconfigured for the demo.")
    unit("DEMO-FZ-01", "DEMO freezer (sensor not yet connected)", category="other", location="DEMO store",
         storage_type="freezer", expected_interval_min=15, notes="No sensor connected; limits not configured.")
    db.execute("UPDATE storage_units SET simulator_enabled = 1 WHERE unit_code IN ('DEMO-HS-01','DEMO-HS-02','DEMO-OC-01')")

    def series(hours: float, step_min: float, end_offset_min: float, fn) -> list[tuple[Any, float]]:
        n = int(hours * 60 / step_min)
        end = now - timedelta(minutes=end_offset_min)
        return [(end - timedelta(minutes=step_min * (n - i)), fn(i, n)) for i in range(n + 1)]

    _insert_history(db, a["id"], series(24, 5, 1, lambda i, n: mid + 0.4 * math.sin(i / 20) + rng.gauss(0, 0.12)))
    _insert_history(db, b["id"], series(24, 5, 1, lambda i, n: mid + rng.gauss(0, 0.12) + max(0, (i - (n - 24)) / 24)
                                        * (thr["warn_high_c"] + 0.35 - mid)))
    _insert_history(db, r["id"], series(21, 10, 180, lambda i, n: mid + 0.3 + rng.gauss(0, 0.1)))
    _insert_history(db, o["id"], series(24, 10, 1, lambda i, n: 34.0 + rng.gauss(0, 0.2)))

    def item(code: str, **kw) -> None:
        inventory.create(db, notifier, {"item_code": code, **kw}, DEMO_ACTOR, is_demo=True)

    hrs = lambda h: rules.fmt_utc(now + timedelta(hours=h))
    item("DEMO-CX-0001", category="cornea", marker_study="DEMO PAMR study", unit_id=a["id"], position="Shelf 1 / slot 3",
         stored_utc=hrs(-30), status="in_storage", deadline_utc=hrs(96), review_due_utc=hrs(20),
         protocol_ref="DEMO-SOP-001 (illustrative)")
    item("DEMO-CX-0002", category="cornea", marker_study="DEMO ZO-1 study", unit_id=a["id"], position="Shelf 1 / slot 4",
         stored_utc=hrs(-60), status="under_review", deadline_utc=hrs(10), review_due_utc=hrs(-2),
         protocol_ref="DEMO-SOP-001 (illustrative)")
    item("DEMO-CX-0003", category="cornea", marker_study="DEMO PAMR study", unit_id=b["id"], position="Shelf 2 / slot 1",
         stored_utc=hrs(-120), status="on_hold", deadline_utc=hrs(-3), protocol_ref="DEMO-SOP-001 (illustrative)")
    item("DEMO-CX-0004", category="cornea", marker_study="DEMO PAMR study", unit_id=o["id"], position="Rack A",
         stored_utc=hrs(-12), status="in_storage", protocol_ref="DEMO-SOP-002 (illustrative)")
    item("DEMO-CX-0005", category="cornea", marker_study="", status="registered", notes="Registered, not yet stored.")
    item("DEMO-RG-0001", category="culture_media", marker_study="", unit_id=r["id"], position="Door shelf",
         stored_utc=hrs(-200), status="in_storage", deadline_utc=hrs(400), notes="DEMO media lot A")
    item("DEMO-RG-0002", category="reagent", marker_study="", unit_id=r["id"], position="Box 2",
         stored_utc=hrs(-48), status="in_storage", notes="DEMO antibody aliquots")

    update_section(db, "demo", {**get_section(db, "demo"), "simulator_enabled": True}, actor)
    actions = alerts.sweep(db, notifier)
    db.audit(actor, "demo.seed", "demo", "", {"units": list(units), "alert_actions": len(actions)}, True)
    return {"units": len(units), "items": 7, "alert_actions": actions}


def reset(db: Database, actor: str) -> dict[str, int]:
    counts = {
        "alerts": db.scalar("SELECT COUNT(*) FROM alerts WHERE is_demo = 1"),
        "readings": db.scalar("SELECT COUNT(*) FROM readings WHERE is_demo = 1"),
        "items": db.scalar("SELECT COUNT(*) FROM inventory_items WHERE is_demo = 1"),
        "units": db.scalar("SELECT COUNT(*) FROM storage_units WHERE is_demo = 1"),
    }
    with db.tx() as conn:
        conn.execute("DELETE FROM notifications WHERE is_demo = 1")
        conn.execute("DELETE FROM alerts WHERE is_demo = 1")
        conn.execute("DELETE FROM readings WHERE is_demo = 1")
        conn.execute("DELETE FROM inventory_items WHERE is_demo = 1")
        conn.execute("DELETE FROM storage_units WHERE is_demo = 1")
    update_section(db, "demo", {**get_section(db, "demo"), "simulator_enabled": False}, actor)
    db.audit(actor, "demo.reset", "demo", "", counts, True)
    return counts


def simulator_tick(db: Database, notifier, rng: random.Random | None = None) -> int:
    """Write one synthetic reading per due DEMO unit (only when the demo simulator is enabled)."""
    if not get_section(db, "demo")["simulator_enabled"]:
        return 0
    rng = rng or random.Random()
    now = rules.now_utc()
    written = 0
    for unit in db.query("SELECT * FROM storage_units WHERE is_demo = 1 AND simulator_enabled = 1 AND active = 1"):
        latest = storage.latest_reading(db, unit["id"])
        age = rules.age_minutes(latest["recorded_utc"], now) if latest else None
        if age is not None and age < unit["expected_interval_min"]:
            continue
        limits = rules.Limits.from_unit(unit)
        if limits.configured:
            lo = limits.warn_low if limits.warn_low is not None else limits.lower
            hi = limits.warn_high if limits.warn_high is not None else limits.upper
            target = (lo + hi) / 2
        else:
            target = latest["temperature_c"] if latest and latest["temperature_c"] is not None else 20.0
        last = latest["temperature_c"] if latest and latest["temperature_c"] is not None else target
        value = last + 0.3 * (target - last) + rng.gauss(0, 0.12)
        door = 0 if unit["door_monitoring"] else None
        storage.add_reading(db, notifier, unit["id"], source="simulator", actor="demo-simulator",
                            temperature_c=round(value, 2), door_open=door)
        written += 1
    return written


SCENARIOS = ("above_upper", "below_lower", "warning_high", "sensor_error", "door_open", "recover")


def trigger_scenario(db: Database, notifier, unit_id: int, scenario: str, actor: str) -> dict[str, Any]:
    unit = storage.get_unit(db, unit_id)
    if unit is None:
        raise DemoError("Storage unit not found")
    if not unit["is_demo"]:
        raise DemoError("Demo scenarios can only be run on DEMO storage units")
    if scenario not in SCENARIOS:
        raise DemoError(f"scenario must be one of {SCENARIOS}")
    limits = rules.Limits.from_unit(unit)
    if scenario != "sensor_error" and not limits.configured:
        raise DemoError("This DEMO unit has LIMITS NOT CONFIGURED; choose a unit with demo thresholds")
    kw: dict[str, Any] = {}
    if scenario == "above_upper":
        kw["temperature_c"] = limits.upper + 2.5
    elif scenario == "below_lower":
        kw["temperature_c"] = limits.lower - 2.0
    elif scenario == "warning_high":
        if limits.warn_high is None:
            raise DemoError("No warning threshold configured for this unit")
        kw["temperature_c"] = (limits.warn_high + limits.upper) / 2
    elif scenario == "sensor_error":
        kw.update(sensor_status="error", error_code="DEMO_PROBE_FAULT")
    elif scenario == "door_open":
        if not unit["door_monitoring"]:
            raise DemoError("Door monitoring is not enabled for this unit")
        lo = limits.warn_low if limits.warn_low is not None else limits.lower
        hi = limits.warn_high if limits.warn_high is not None else limits.upper
        kw.update(temperature_c=(lo + hi) / 2, door_open=1)
    else:
        lo = limits.warn_low if limits.warn_low is not None else limits.lower
        hi = limits.warn_high if limits.warn_high is not None else limits.upper
        kw["temperature_c"] = (lo + hi) / 2
        if unit["door_monitoring"]:
            kw["door_open"] = 0
    result = storage.add_reading(db, notifier, unit_id, source="simulator", actor=actor,
                                 note=f"DEMO scenario: {scenario}", **kw)
    db.audit(actor, "demo.scenario", "storage_unit", unit_id, {"scenario": scenario}, True)
    return result
