"""Rule-based alert engine: evaluation, deduplication, recovery and staff workflow.

Lifecycle: ``open -> acknowledged -> investigating -> resolved``. Independently, each alert
tracks whether its triggering condition is still active (``condition_active``). There is at
most one unresolved alert per ``dedup_key`` (enforced by a unique partial index):

- a repeat of an active condition updates the alert (``suppressed_repeats``), no new alert;
- a higher severity escalates the same alert and notifies again;
- recovery clears ``condition_active`` (and resolves only if auto-resolve is enabled);
- a recurrence before staff resolution re-arms the same alert (``occurrences`` + 1);
- after resolution a recurrence opens a new alert.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from . import rules
from .db import Database, utcnow
from .settings_store import get_section

SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}
TRANSITIONS = {
    "acknowledge": {"open"},
    "investigate": {"open", "acknowledged"},
    "resolve": {"open", "acknowledged", "investigating"},
}


class AlertError(ValueError):
    pass


def _event(db: Database, alert_id: int, actor: str, event: str, detail: str = "") -> None:
    db.execute("INSERT INTO alert_events(alert_id, utc, actor, event, detail) VALUES(?,?,?,?,?)",
               (alert_id, utcnow(), actor, event, detail))


def get_alert(db: Database, alert_id: int) -> dict[str, Any] | None:
    return db.one("SELECT * FROM alerts WHERE id = ?", (alert_id,))


def active_alert(db: Database, key: str) -> dict[str, Any] | None:
    return db.one("SELECT * FROM alerts WHERE dedup_key = ? AND status <> 'resolved'", (key,))


def trigger(db: Database, notifier, *, key: str, rule: str, scope_type: str, severity: str, title: str,
            message: str, is_demo: bool, unit_id: int | None = None, item_id: int | None = None,
            threshold: str = "", current: str = "", previous: str = "", reading_id: int | None = None,
            actor: str = "system") -> tuple[dict[str, Any], str]:
    """Create or update the single active alert for ``key``. Returns (alert, action)."""
    now = utcnow()
    existing = active_alert(db, key)
    if existing is None:
        cur = db.execute(
            "INSERT INTO alerts(dedup_key, rule, scope_type, unit_id, item_id, severity, title, message, threshold_text,"
            " current_value, previous_value, reading_id, event_utc, last_triggered_utc, is_demo)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (key, rule, scope_type, unit_id, item_id, severity, title, message, threshold, current, previous,
             reading_id, now, now, 1 if is_demo else 0))
        alert = get_alert(db, cur.lastrowid)
        _event(db, alert["id"], actor, "created", message)
        db.audit(actor, "alert.created", "alert", alert["id"], {"rule": rule, "severity": severity, "key": key}, is_demo)
        if notifier:
            notifier.enqueue(alert)
        return alert, "created"

    escalate = SEVERITY_RANK[severity] > SEVERITY_RANK[existing["severity"]]
    fields = {"last_triggered_utc": now, "current_value": current, "previous_value": existing["current_value"] or previous,
              "reading_id": reading_id}
    if escalate:
        fields.update(severity=severity, rule=rule, title=title, message=message, threshold_text=threshold)
    if not existing["condition_active"]:
        fields.update(condition_active=1, recovered_utc=None, occurrences=existing["occurrences"] + 1)
        action = "retriggered"
    elif escalate:
        action = "escalated"
    else:
        fields["suppressed_repeats"] = existing["suppressed_repeats"] + 1
        action = "suppressed"
    db.execute(f"UPDATE alerts SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?", [*fields.values(), existing["id"]])
    alert = get_alert(db, existing["id"])
    if action != "suppressed":
        _event(db, alert["id"], actor, action, message)
        db.audit(actor, f"alert.{action}", "alert", alert["id"], {"rule": rule, "severity": alert["severity"]}, is_demo)
        if escalate and notifier:
            notifier.enqueue(alert)
    return alert, action


def recover(db: Database, key: str, detail: str, actor: str = "system") -> dict[str, Any] | None:
    existing = active_alert(db, key)
    if existing is None or not existing["condition_active"]:
        return None
    now = utcnow()
    db.execute("UPDATE alerts SET condition_active = 0, recovered_utc = ? WHERE id = ?", (now, existing["id"]))
    _event(db, existing["id"], actor, "condition_cleared", detail)
    db.audit(actor, "alert.recovered", "alert", existing["id"], {"detail": detail}, bool(existing["is_demo"]))
    if get_section(db, "alerts")["auto_resolve_on_recovery"]:
        db.execute("UPDATE alerts SET status='resolved', resolved_utc=?, resolved_by='system', resolution=? WHERE id=?",
                   (now, f"Auto-resolved on recovery: {detail}", existing["id"]))
        _event(db, existing["id"], actor, "auto_resolved", detail)
    return get_alert(db, existing["id"])


# ------------------------------------------------------------------ staff workflow

def act(db: Database, alert_id: int, action: str, actor: str, note: str = "", assignee: str = "") -> dict[str, Any]:
    alert = get_alert(db, alert_id)
    if alert is None:
        raise AlertError("Alert not found")
    note = (note or "").strip()
    now = utcnow()
    if action == "note":
        if not note:
            raise AlertError("A note is required")
        _event(db, alert_id, actor, "note", note)
    elif action == "assign":
        if alert["status"] == "resolved":
            raise AlertError("Resolved alerts cannot be reassigned")
        assignee = (assignee or "").strip()
        if not assignee or len(assignee) > 80:
            raise AlertError("Assignee is required (max 80 characters)")
        db.execute("UPDATE alerts SET assigned_to = ? WHERE id = ?", (assignee, alert_id))
        _event(db, alert_id, actor, "assigned", f"to {assignee}" + (f" — {note}" if note else ""))
    elif action in TRANSITIONS:
        if alert["status"] not in TRANSITIONS[action]:
            raise AlertError(f"Cannot {action} an alert that is {alert['status']}")
        if action == "acknowledge":
            db.execute("UPDATE alerts SET status='acknowledged', acknowledged_by=?, acknowledged_utc=? WHERE id=?", (actor, now, alert_id))
        elif action == "investigate":
            db.execute("UPDATE alerts SET status='investigating' WHERE id=?", (alert_id,))
            if not alert["acknowledged_utc"]:
                db.execute("UPDATE alerts SET acknowledged_by=?, acknowledged_utc=? WHERE id=?", (actor, now, alert_id))
        else:
            if not note:
                raise AlertError("Resolution details are required")
            db.execute("UPDATE alerts SET status='resolved', resolution=?, resolved_by=?, resolved_utc=? WHERE id=?",
                       (note, actor, now, alert_id))
            if alert["condition_active"]:
                note += " [resolved while condition still active — a new alert opens if it persists]"
        _event(db, alert_id, actor, {"acknowledge": "acknowledged", "investigate": "investigating", "resolve": "resolved"}[action], note)
    else:
        raise AlertError(f"Unknown action {action!r}")
    db.audit(actor, f"alert.{action}", "alert", alert_id, {"note": note, "assignee": assignee}, bool(alert["is_demo"]))
    return get_alert(db, alert_id)


# ------------------------------------------------------------------ evaluation

def _fmt(t: float | None) -> str:
    return "" if t is None else f"{t:g} °C"


def evaluate_unit(db: Database, notifier, unit_id: int, now: datetime | None = None) -> list[tuple[str, str]]:
    """Evaluate every storage rule for one unit against its latest data. Returns (key, action) pairs."""
    now = now or rules.now_utc()
    unit = db.one("SELECT * FROM storage_units WHERE id = ?", (unit_id,))
    if unit is None or not unit["active"]:
        return []
    enabled = get_section(db, "alerts")["rules_enabled"]
    stale_factor = get_section(db, "monitoring")["stale_factor"]
    history = db.query("SELECT * FROM readings WHERE unit_id = ? ORDER BY recorded_utc DESC, id DESC LIMIT 500", (unit_id,))
    latest = history[0] if history else None
    previous_valid = next((r for r in history[1:] if r["sensor_status"] == "ok"), None)
    limits = rules.Limits.from_unit(unit)
    demo = bool(unit["is_demo"])
    prefix = f"unit:{unit_id}:"
    label = f"{unit['unit_code']} {unit['name']}"
    out: list[tuple[str, str]] = []
    common = dict(scope_type="storage_unit", unit_id=unit_id, is_demo=demo)

    def fire(name: str, rule: str, severity: str, title: str, message: str, **kw) -> None:
        if enabled.get(rule, True):
            _, action = trigger(db, notifier, key=prefix + name, rule=rule, severity=severity, title=title,
                                message=message, **common, **kw)
            out.append((prefix + name, action))

    def clear(name: str, detail: str) -> None:
        if recover(db, prefix + name, detail):
            out.append((prefix + name, "recovered"))

    stale_limit = rules.stale_after_minutes(unit["expected_interval_min"], stale_factor)
    if latest is None:
        created_age = rules.age_minutes(unit["created_utc"], now) or 0
        if created_age > stale_limit:
            fire("stale", "stale_reading", "warning", f"No reading received — {label}",
                 f"{label} has never reported a reading (expected every {unit['expected_interval_min']:g} min).",
                 threshold=f"reading expected within {stale_limit:g} min")
        return out
    stale = rules.is_stale(latest["recorded_utc"], unit["expected_interval_min"], stale_factor, now)
    if stale:
        age = rules.age_minutes(latest["recorded_utc"], now)
        fire("stale", "stale_reading", "warning", f"Stale readings — {label}",
             f"Last reading at {latest['recorded_utc']} ({age:.0f} min ago); status is UNKNOWN until fresh data arrive.",
             threshold=f"reading expected within {stale_limit:g} min", current=f"last {latest['recorded_utc']}")
        return out  # temperature conditions are neither raised nor cleared from stale data
    clear("stale", f"fresh reading at {latest['recorded_utc']}")

    if latest["sensor_status"] == "error":
        fire("sensor_error", "sensor_error", "critical", f"Sensor error — {label}",
             f"Sensor reported error '{latest['error_code'] or 'unspecified'}' at {latest['recorded_utc']}.",
             current=latest["error_code"] or "error", reading_id=latest["id"])
        return out
    clear("sensor_error", f"valid reading at {latest['recorded_utc']}")

    t = latest["temperature_c"]
    if limits.configured:
        z = rules.zone(t, limits)
        ctx = dict(current=_fmt(t), previous=_fmt(previous_valid["temperature_c"]) if previous_valid else "",
                   threshold=limits.describe(), reading_id=latest["id"])
        if z == "critical_high":
            fire("temp_high", "above_upper_bound", "critical", f"Above upper limit — {label}",
                 f"{t:g} °C at {latest['recorded_utc']} exceeds the upper limit {limits.upper:g} °C.", **ctx)
        elif z == "warning_high":
            fire("temp_high", "above_warning_threshold", "warning", f"Above warning threshold — {label}",
                 f"{t:g} °C at {latest['recorded_utc']} exceeds the warning threshold {limits.warn_high:g} °C.", **ctx)
        else:
            clear("temp_high", f"{t:g} °C at {latest['recorded_utc']}")
        if z == "critical_low":
            fire("temp_low", "below_lower_bound", "critical", f"Below lower limit — {label}",
                 f"{t:g} °C at {latest['recorded_utc']} is below the lower limit {limits.lower:g} °C.", **ctx)
        elif z == "warning_low":
            fire("temp_low", "below_warning_threshold", "warning", f"Below warning threshold — {label}",
                 f"{t:g} °C at {latest['recorded_utc']} is below the warning threshold {limits.warn_low:g} °C.", **ctx)
        else:
            clear("temp_low", f"{t:g} °C at {latest['recorded_utc']}")
        duration = rules.excursion_minutes(history, limits)
        if duration is None:
            clear("excursion", f"back within limits at {latest['recorded_utc']}")
        elif limits.excursion_minutes is not None and duration >= limits.excursion_minutes:
            fire("excursion", "excursion_duration", "critical", f"Sustained excursion — {label}",
                 f"Out of permitted limits continuously for {duration:.0f} min (configured maximum {limits.excursion_minutes:g} min).",
                 **{**ctx, "threshold": f"{limits.describe()}; max excursion {limits.excursion_minutes:g} min"})

    if unit["door_monitoring"] and latest["door_open"] is not None:
        if latest["door_open"] == 1:
            fire("door", "door_open", "warning", f"Door open — {label}",
                 f"Connected source reported the door open at {latest['recorded_utc']}.", current="door open", reading_id=latest["id"])
        else:
            clear("door", f"door reported closed at {latest['recorded_utc']}")
    return out


def evaluate_item(db: Database, notifier, item: dict[str, Any], now: datetime | None = None) -> list[tuple[str, str]]:
    now = now or rules.now_utc()
    inv = get_section(db, "inventory")
    alert_cfg = get_section(db, "alerts")
    enabled = alert_cfg["rules_enabled"]
    prefix = f"item:{item['id']}:"
    out: list[tuple[str, str]] = []
    terminal = item["status"] in inv["terminal_statuses"]
    common = dict(scope_type="inventory_item", item_id=item["id"], unit_id=item["unit_id"], is_demo=bool(item["is_demo"]))

    state = "" if terminal else rules.deadline_state(item["deadline_utc"], alert_cfg["deadline_warning_hours"], now)
    if state == "missed" and enabled["deadline_missed"]:
        _, a = trigger(db, notifier, key=prefix + "deadline", rule="deadline_missed", severity="critical",
                       title=f"Protocol deadline missed — {item['item_code']}",
                       message=f"Configured deadline {item['deadline_utc']} has passed (status: {item['status']}).",
                       threshold=f"deadline {item['deadline_utc']} ({item['protocol_ref'] or 'protocol ref not recorded'})",
                       current=f"now {rules.fmt_utc(now)}", **common)
        out.append((prefix + "deadline", a))
    elif state == "approaching" and enabled["deadline_approaching"]:
        _, a = trigger(db, notifier, key=prefix + "deadline", rule="deadline_approaching", severity="warning",
                       title=f"Protocol deadline approaching — {item['item_code']}",
                       message=f"Configured deadline {item['deadline_utc']} is within {alert_cfg['deadline_warning_hours']:g} h.",
                       threshold=f"warn {alert_cfg['deadline_warning_hours']:g} h before {item['deadline_utc']}",
                       current=f"now {rules.fmt_utc(now)}", **common)
        out.append((prefix + "deadline", a))
    elif not state:
        if recover(db, prefix + "deadline", "item closed" if terminal else "deadline cleared or changed"):
            out.append((prefix + "deadline", "recovered"))

    overdue = not terminal and rules.deadline_state(item["review_due_utc"], 0, now) == "missed"
    if overdue and enabled["review_overdue"]:
        _, a = trigger(db, notifier, key=prefix + "review", rule="review_overdue", severity="warning",
                       title=f"Human review overdue — {item['item_code']}",
                       message=f"Review was due at {item['review_due_utc']}.",
                       threshold=f"review due {item['review_due_utc']}", current=f"now {rules.fmt_utc(now)}", **common)
        out.append((prefix + "review", a))
    elif not overdue:
        if recover(db, prefix + "review", "review completed, rescheduled or item closed"):
            out.append((prefix + "review", "recovered"))
    return out


def sweep(db: Database, notifier, now: datetime | None = None) -> list[tuple[str, str]]:
    """Scheduler entry point: staleness/deadline checks across every active unit and item."""
    now = now or rules.now_utc()
    out: list[tuple[str, str]] = []
    for unit in db.query("SELECT id FROM storage_units WHERE active = 1"):
        out += evaluate_unit(db, notifier, unit["id"], now)
    for item in db.query("SELECT * FROM inventory_items"):
        out += evaluate_item(db, notifier, item, now)
    return out
