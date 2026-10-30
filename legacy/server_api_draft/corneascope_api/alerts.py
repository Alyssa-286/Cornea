"""Rule-based alert engine with event deduplication and recovery transitions.

Alert rules and the alert lifecycle (open -> acknowledged -> resolved, with recovery on
condition-clear) live here. A new reading is evaluated immediately; the background scheduler
re-checks staleness and inventory deadlines and recovers resolved conditions. One active alert
per ``dedup_key``: repeat triggers update ``last_seen`` and ``trigger_count`` instead of
creating duplicates.
"""

from __future__ import annotations

from typing import Any

from . import thresholds as th
from .config import ServerSettings
from .db import Database, utcnow

SEVERITIES = ("info", "warning", "critical")


def _trigger_alert(
    db: Database,
    *,
    dedup_key: str,
    rule: str,
    scope_type: str,
    scope_id: str,
    severity: str,
    message: str,
    threshold: str = "",
    current: str = "",
    previous: str = "",
    is_demo: bool,
    actor: str = "system",
) -> dict[str, Any] | None:
    """Create or refresh (deduplicate) an active alert. Returns the alert row."""
    if severity not in SEVERITIES:
        severity = "warning"
    now = utcnow()
    existing = db.one(
        "SELECT * FROM alerts WHERE dedup_key = ? AND status IN ('open','acknowledged')",
        (dedup_key,),
    )
    if existing:
        updates: list[str] = ["last_seen_utc = ?", "trigger_count = trigger_count + 1"]
        params: list[Any] = [now]
        # escalate only, never silently de-escalate an active alert
        if th.STATUS_RANK.get(severity, -1) > {"info": -1, "warning": 1, "critical": 2}.get(existing["severity"], -1):
            updates.append("severity = ?")
            params.append(severity)
        updates.append("current_value = ?")
        params.append(current)
        updates.append("previous_value = ?")
        params.append(existing["current_value"] or previous)
        params.append(existing["id"])
        db.execute(f"UPDATE alerts SET {', '.join(updates)} WHERE id = ?", params)
        db.audit(actor, "alert.repeat", "alert", existing["id"],
                 {"rule": rule, "count": existing["trigger_count"] + 1})
        return db.one("SELECT * FROM alerts WHERE id = ?", (existing["id"],))
    cur = db.execute(
        "INSERT INTO alerts(dedup_key, rule, scope_type, scope_id, severity, message, threshold,"
        " current_value, previous_value, event_utc, last_seen_utc, is_demo)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (dedup_key, rule, scope_type, scope_id, severity, message, threshold, current, previous, now, now,
         1 if is_demo else 0),
    )
    alert_id = cur.lastrowid
    db.audit(actor, "alert.created", "alert", alert_id,
             {"rule": rule, "scope": f"{scope_type}:{scope_id}", "severity": severity,
              "demo": is_demo})
    return db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))


def resolve_alert(db: Database, dedup_key: str, reason: str, actor: str = "system") -> dict[str, Any] | None:
    """Resolve the active alert for dedup_key when its condition has recovered."""
    existing = db.one("SELECT * FROM alerts WHERE dedup_key = ? AND status IN ('open','acknowledged')", (dedup_key,))
    if not existing:
        return None
    db.execute(
        "UPDATE alerts SET status='resolved', resolved_utc=?, resolved_by=?, resolution_note=?, last_seen_utc=? WHERE id=?",
        (utcnow(), actor, reason, utcnow(), existing["id"]),
    )
    db.audit(actor, "alert.recovered", "alert", existing["id"], {"rule": existing["rule"], "reason": reason})
    return db.one("SELECT * FROM alerts WHERE id = ?", (existing["id"],))


def resolve_open_for_unit(db: Database, unit_key: str, keep_dedup_keys: set[str], reason: str) -> list[dict[str, Any]]:
    """Resolve active unit-scope alerts whose dedup_key is NOT among keep_dedup_keys."""
    recovered = []
    for row in db.query(
        "SELECT * FROM alerts WHERE scope_type='storage_unit' AND scope_id=? AND status IN ('open','acknowledged')",
        (unit_key,),
    ):
        if row["dedup_key"] not in keep_dedup_keys:
            resolved = resolve_alert(db, row["dedup_key"], reason)
            if resolved:
                recovered.append(resolved)
    return recovered


def ack_alert(db: Database, alert_id: int, actor: str) -> dict[str, Any] | None:
    row = db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    if not row or row["status"] == "resolved":
        return db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))
    db.execute("UPDATE alerts SET status='acknowledged', acked_by=?, acked_utc=? WHERE id=?", (actor, utcnow(), alert_id))
    db.audit(actor, "alert.acknowledged", "alert", alert_id)
    return db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))


def assign_alert(db: Database, alert_id: int, actor: str, assignee: str) -> dict[str, Any] | None:
    db.execute("UPDATE alerts SET assigned_to=? WHERE id=?", (assignee, alert_id))
    db.audit(actor, "alert.assigned", "alert", alert_id, {"assignee": assignee})
    return db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))


def resolve_alert_manual(db: Database, alert_id: int, actor: str, note: str) -> dict[str, Any] | None:
    db.execute(
        "UPDATE alerts SET status='resolved', resolved_utc=?, resolved_by=?, resolution_note=? WHERE id=?",
        (utcnow(), actor, note, alert_id),
    )
    db.audit(actor, "alert.resolved", "alert", alert_id, {"note": note})
    # allow the dedup key to fire again only after this closeout
    return db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))


# ---------------- evaluation over current state ----------------

def unit_dedup_key(unit_key: str, rule: str, zone: str = "") -> str:
    return f"{unit_key}::{rule}::{zone or '-'}"


def evaluate_unit_state(db: Database, unit: dict[str, Any], settings: ServerSettings,
                        now=None) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate status + alert triggers/recoveries for one unit.

    Returns (status_result, triggered_alerts, recovered_alerts). Does not send notifications.
    """
    limits = th.Limits.from_unit(unit)
    interval = float(unit.get("sensor_interval_min") or 15)
    latest = db.one(
        "SELECT * FROM readings WHERE unit_id=? AND status='ok' ORDER BY recorded_utc DESC, id DESC LIMIT 1",
        (unit["id"],),
    )
    latest_error = db.one(
        "SELECT * FROM readings WHERE unit_id=? AND status='error' ORDER BY recorded_utc DESC, id DESC LIMIT 1",
        (unit["id"],),
    )
    status = th.unit_status(limits=limits, interval_min=interval,
                            stale_factor=settings.stale_factor, latest=latest,
                            latest_error=latest_error, now=now)
    is_demo = bool(unit.get("is_demo"))
    triggered: list[dict[str, Any]] = []

    def fire(rule: str, zone: str, severity: str, message: str, threshold: str = "", current: str = "", previous: str = "") -> None:
        key = unit_dedup_key(unit["unit_key"], rule, zone)
        alert = _trigger_alert(db, dedup_key=key, rule=rule, scope_type="storage_unit", scope_id=unit["unit_key"],
                               severity=severity, message=message, threshold=threshold, current=current,
                               previous=previous, is_demo=is_demo)
        if alert:
            triggered.append(alert)

    prev_row = None
    if latest:
        cohort = db.query(
            "SELECT * FROM readings WHERE unit_id=? AND status='ok' AND (recorded_utc < ? OR (recorded_utc = ? AND id < ?))"
            " ORDER BY recorded_utc DESC, id DESC LIMIT 1",
            (unit["id"], latest["recorded_utc"], latest["recorded_utc"], latest["id"]),
        )
        prev_row = cohort[0] if cohort else None

    limit_text = limits.describe()

    if status.get("reason") and status["reason"].startswith("sensor error"):
        fire("sensor_error", "error", "critical",
             f"Sensor on {unit['unit_key']} reported an error; readings unavailable.",
             threshold="sensor reporting", current=status["reason"])
    elif latest is not None:
        temp = latest.get("temperature_c")
        zone = status.get("zone", "unknown")
        seg = f"{temp} °C" if temp is not None else "no value"
        if zone.startswith("critical"):
            fire("temp_out_of_bounds", zone, "critical",
                 f"{unit['name']} ({unit['unit_key']}): {seg} is outside permitted bounds ({limit_text}).",
                 threshold=limit_text, current=seg,
                 previous=(f"{prev_row['temperature_c']} °C" if prev_row and prev_row["temperature_c"] is not None else ""))
        elif zone.startswith("warning"):
            fire("temp_out_of_warn", zone, "warning",
                 f"{unit['name']} ({unit['unit_key']}): {seg} outside warning threshold ({limit_text}).",
                 threshold=limit_text, current=seg,
                 previous=(f"{prev_row['temperature_c']} °C" if prev_row and prev_row["temperature_c"] is not None else ""))
        elif status.get("stale"):
            fire("reading_stale", "-", "warning",
                 f"{unit['name']} ({unit['unit_key']}): no fresh reading within the expected interval.",
                 threshold=f"≤ {interval:g} min (fresh window {settings.stale_factor:g}×)",
                 current=latest["recorded_utc"] or "")
        elif latest.get("door_open") == 1:
            fire("door_open", "-", "warning", f"{unit['name']} ({unit['unit_key']}): door reported open.",
                 threshold="door_open = 0", current="open")
    elif status["status"] == "unknown" and not status["limits_configured"]:
        fire("limits_not_configured", "-", "warning", f"{unit['unit_key']} LIMITS NOT CONFIGURED — cannot claim compliance.",
             threshold="protocol-defined limits")

    keep: set[str] = set()
    if status.get("reason", "").startswith("sensor error"):
        keep.add(unit_dedup_key(unit["unit_key"], "sensor_error", "error"))
    if latest is not None:
        zone = status.get("zone", "unknown")
        if zone.startswith("critical"):
            keep.add(unit_dedup_key(unit["unit_key"], "temp_out_of_bounds", zone))
        if zone.startswith("warning"):
            keep.add(unit_dedup_key(unit["unit_key"], "temp_out_of_warn", zone))
        if status.get("stale"):
            keep.add(unit_dedup_key(unit["unit_key"], "reading_stale", "-"))
        if latest.get("door_open") == 1:
            keep.add(unit_dedup_key(unit["unit_key"], "door_open", "-"))
    if not limits.configured:
        keep.add(unit_dedup_key(unit["unit_key"], "limits_not_configured", "-"))

    recovered = resolve_open_for_unit(db, unit["unit_key"], keep, "condition recovered")
    return status, triggered, recovered


def evaluate_deadlines(db: Database, settings: ServerSettings, now=None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deadline-approaching / missed / overdue-review alerts for inventory items."""
    triggered: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    for item in db.query("SELECT * FROM inventory_items"):
        active_states = {"stored", "in_review"}
        if item["status"] not in active_states:
            keep: set[str] = set()
            for rule in ("inventory_deadline", "overdue_review"):
                key = f"{item['item_key']}::{rule}::-"
                row = db.one("SELECT id FROM alerts WHERE dedup_key=? AND status IN ('open','acknowledged')", (key,))
                if row:
                    res = resolve_alert(db, key, "item is no longer active")
                    if res:
                        recovered.append(res)
            continue
        ago = item["status"] == "in_review"
        cond = th.deadline_condition(item.get("review_deadline_utc"), settings.deadline_warn_hours)
        key_deadline = f"{item['item_key']}::inventory_deadline::-"
        key_review = f"{item['item_key']}::overdue_review::-"
        if ago:
            triggered.extend(
                [a for a in [_trigger_deadline_or_review(db, item, key_review, "overdue_review",
                                                         "human review overdue")] if a])
        if cond in {"approaching", "missed"}:
            sev = "warning" if cond == "approaching" else "critical"
            triggered.extend([a for a in [
                _trigger_deadline_or_review(db, item, key_deadline, "inventory_deadline",
                                            f"protocol deadline {cond}", sev)] if a])
        keep = {key_review} if ago else set()
        if cond in {"approaching", "missed"}:
            keep.add(key_deadline)
        for rule, key in (("inventory_deadline", key_deadline), ("overdue_review", key_review)):
            if key not in keep:
                res = resolve_alert(db, key, "deadline reset")
                if res:
                    recovered.append(res)
    return triggered, recovered


def _trigger_deadline_or_review(db: Database, item: dict[str, Any], key: str, rule: str,
                                label: str, severity: str = "warning") -> dict[str, Any] | None:
    existing = db.one("SELECT id FROM alerts WHERE dedup_key=? AND status IN ('open','acknowledged')", (key,))
    if existing:
        db.execute("UPDATE alerts SET last_seen_utc=?, trigger_count=trigger_count+1 WHERE id=?",
                   (utcnow(), existing["id"]))
        return None
    message = f"{item['item_key']} ({item['kind']}): {label}" + (
        f" — deadline {item['review_deadline_utc']}" if item.get("review_deadline_utc") else "")
    cur = db.execute(
        "INSERT INTO alerts(dedup_key, rule, scope_type, scope_id, severity, message, threshold, event_utc, last_seen_utc, is_demo)"
        " VALUES(?,?,?,?,?,?,?,?,?,?)",
        (key, rule, "inventory_item", item["item_key"], severity, message,
         item.get("review_deadline_utc") or "", utcnow(), utcnow(), 1 if item.get("is_demo") else 0),
    )
    db.audit("system", "alert.created", "alert", cur.lastrowid, {"rule": rule, "scope": item["item_key"]})
    return db.one("SELECT * FROM alerts WHERE id = ?", (cur.lastrowid,))
