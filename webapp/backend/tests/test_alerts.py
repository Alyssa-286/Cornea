from datetime import timedelta

import pytest

from corneascope_server import alerts, inventory, rules, storage

LIMITS = dict(lower_limit_c=2.0, upper_limit_c=8.0, warn_low_c=3.0, warn_high_c=7.0, excursion_minutes=30)


def unit_with(db, **kw):
    return storage.create_unit(db, {"unit_code": "A-1", "name": "Fridge", "expected_interval_min": 5, **LIMITS, **kw}, "t")


def read(db, notifier, unit, temp=None, minutes_ago=0, **kw):
    when = rules.fmt_utc(rules.now_utc() - timedelta(minutes=minutes_ago))
    return storage.add_reading(db, notifier, unit["id"], source="manual", actor="op", temperature_c=temp, recorded_utc=when, **kw)


def active(db):
    return db.query("SELECT * FROM alerts WHERE status <> 'resolved' ORDER BY id")


def test_threshold_crossing_creates_one_alert(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 5.0)
    assert active(db) == []
    result = read(db, notifier, unit, 9.0)
    rows = active(db)
    assert len(rows) == 1 and rows[0]["rule"] == "above_upper_bound" and rows[0]["severity"] == "critical"
    assert rows[0]["current_value"] == "9 °C" and rows[0]["previous_value"] == "5 °C"
    assert "8" in rows[0]["threshold_text"]
    assert ("unit:%d:temp_high" % unit["id"], "created") in result["alert_actions"]
    assert len(notifier.enqueued) == 1


def test_below_lower_bound(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 1.0)
    assert [a["rule"] for a in active(db)] == ["below_lower_bound"]


def test_duplicate_suppression(db, notifier):
    unit = unit_with(db)
    for t in (9.0, 9.2, 9.4, 9.1):
        read(db, notifier, unit, t)
    rows = active(db)
    assert len(rows) == 1
    assert rows[0]["suppressed_repeats"] == 3 and rows[0]["occurrences"] == 1
    assert len(notifier.enqueued) == 1
    # repeated scheduler sweeps do not create more alerts either
    for _ in range(3):
        alerts.sweep(db, notifier)
    assert len(active(db)) == 1


def test_warning_escalates_to_critical_on_same_alert(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 7.5)
    read(db, notifier, unit, 9.0)
    rows = active(db)
    assert len(rows) == 1 and rows[0]["severity"] == "critical" and rows[0]["rule"] == "above_upper_bound"
    assert len(notifier.enqueued) == 2  # created + escalated


def test_recovery_and_retrigger(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 9.0)
    result = read(db, notifier, unit, 5.0)
    row = active(db)[0]
    assert row["condition_active"] == 0 and row["recovered_utc"] and row["status"] == "open"
    assert ("unit:%d:temp_high" % unit["id"], "recovered") in result["alert_actions"]
    read(db, notifier, unit, 9.5)
    rows = active(db)
    assert len(rows) == 1 and rows[0]["condition_active"] == 1 and rows[0]["occurrences"] == 2


def test_auto_resolve_on_recovery_setting(db, notifier):
    from corneascope_server.settings_store import update_section
    update_section(db, "alerts", {"auto_resolve_on_recovery": True}, "admin")
    unit = unit_with(db)
    read(db, notifier, unit, 9.0)
    read(db, notifier, unit, 5.0)
    assert active(db) == []
    assert db.one("SELECT * FROM alerts")["resolved_by"] == "system"


def test_acknowledge_assign_investigate_resolve(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 9.0)
    alert_id = active(db)[0]["id"]
    alerts.act(db, alert_id, "acknowledge", "op1", "seen")
    alerts.act(db, alert_id, "assign", "op1", assignee="tech-2")
    alerts.act(db, alert_id, "investigate", "tech-2", "checking door seal")
    with pytest.raises(alerts.AlertError):
        alerts.act(db, alert_id, "resolve", "tech-2", "")
    row = alerts.act(db, alert_id, "resolve", "tech-2", "Door left ajar; closed and verified")
    assert row["status"] == "resolved" and row["acknowledged_by"] == "op1" and row["assigned_to"] == "tech-2"
    events = [e["event"] for e in db.query("SELECT event FROM alert_events WHERE alert_id = ? ORDER BY id", (alert_id,))]
    assert events == ["created", "acknowledged", "assigned", "investigating", "resolved"]
    with pytest.raises(alerts.AlertError):
        alerts.act(db, alert_id, "acknowledge", "op1")
    actions = {a["action"] for a in db.query("SELECT action FROM audit_log WHERE entity='alert'")}
    assert {"alert.acknowledge", "alert.assign", "alert.investigate", "alert.resolve"} <= actions


def test_condition_after_resolution_opens_new_alert(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 9.0)
    first = active(db)[0]["id"]
    alerts.act(db, first, "resolve", "op", "handled")
    read(db, notifier, unit, 9.3)
    rows = active(db)
    assert len(rows) == 1 and rows[0]["id"] != first


def test_stale_reading_alert_and_recovery(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 5.0, minutes_ago=60)
    keys = [a["dedup_key"] for a in active(db)]
    assert keys == [f"unit:{unit['id']}:stale"]
    alerts.sweep(db, notifier)
    assert len(active(db)) == 1
    read(db, notifier, unit, 5.0)
    assert active(db)[0]["condition_active"] == 0


def test_never_reporting_unit_raises_missing_reading(db, notifier):
    unit = unit_with(db)
    db.execute("UPDATE storage_units SET created_utc = ? WHERE id = ?",
               (rules.fmt_utc(rules.now_utc() - timedelta(hours=1)), unit["id"]))
    alerts.sweep(db, notifier)
    assert [a["rule"] for a in active(db)] == ["stale_reading"]


def test_stale_data_does_not_clear_temperature_alert(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 9.0, minutes_ago=60)
    read(db, notifier, unit, 9.0, minutes_ago=0)
    alerts.sweep(db, notifier, now=rules.now_utc() + timedelta(hours=1))
    temp = db.one("SELECT * FROM alerts WHERE rule = 'above_upper_bound'")
    assert temp["condition_active"] == 1


def test_sensor_error_alert(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, None, sensor_status="error", error_code="PROBE")
    assert [a["rule"] for a in active(db)] == ["sensor_error"]
    read(db, notifier, unit, 5.0)
    assert active(db)[0]["condition_active"] == 0


def test_excursion_duration(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 9.0, minutes_ago=40)
    read(db, notifier, unit, 9.1, minutes_ago=20)
    assert not any(a["rule"] == "excursion_duration" for a in active(db))
    read(db, notifier, unit, 9.2, minutes_ago=0)
    assert any(a["rule"] == "excursion_duration" for a in active(db))


def test_door_open_only_when_monitored(db, notifier):
    unit = unit_with(db)
    read(db, notifier, unit, 5.0, door_open=True)
    assert active(db) == []
    storage.update_unit(db, unit["id"], {"door_monitoring": True}, "admin")
    read(db, notifier, unit, 5.0, door_open=True)
    assert [a["rule"] for a in active(db)] == ["door_open"]


def test_disabled_rule_does_not_fire(db, notifier):
    from corneascope_server.settings_store import get_section, update_section
    rules_enabled = {**get_section(db, "alerts")["rules_enabled"], "above_upper_bound": False}
    update_section(db, "alerts", {"rules_enabled": rules_enabled}, "admin")
    unit = unit_with(db)
    read(db, notifier, unit, 9.0)
    assert not any(a["rule"] == "above_upper_bound" for a in active(db))


# ---------------------------------------------------------------- inventory deadlines
def item(db, notifier, **kw):
    return inventory.create(db, notifier, {"item_code": "CX-1", "category": "cornea", "status": "in_storage", **kw}, "op")


def test_deadline_approaching_then_missed(db, notifier):
    now = rules.now_utc()
    it = item(db, notifier, deadline_utc=rules.fmt_utc(now + timedelta(hours=5)))
    assert [a["rule"] for a in active(db)] == ["deadline_approaching"]
    alerts.evaluate_item(db, notifier, inventory.get(db, it["id"]), now=now + timedelta(hours=6))
    rows = active(db)
    assert len(rows) == 1 and rows[0]["rule"] == "deadline_missed" and rows[0]["severity"] == "critical"


def test_deadline_far_away_no_alert_and_closing_item_recovers(db, notifier):
    now = rules.now_utc()
    it = item(db, notifier, deadline_utc=rules.fmt_utc(now - timedelta(hours=1)))
    assert active(db)[0]["rule"] == "deadline_missed"
    inventory.update(db, notifier, it["id"], {"status": "released"}, "op")
    assert active(db)[0]["condition_active"] == 0
    item2 = inventory.create(db, notifier, {"item_code": "CX-2", "deadline_utc": rules.fmt_utc(now + timedelta(days=10))}, "op")
    assert not db.query("SELECT * FROM alerts WHERE item_id = ?", (item2["id"],))


def test_review_overdue(db, notifier):
    it = item(db, notifier, review_due_utc=rules.fmt_utc(rules.now_utc() - timedelta(minutes=5)))
    assert [a["rule"] for a in active(db)] == ["review_overdue"]
    inventory.update(db, notifier, it["id"], {"review_due_utc": rules.fmt_utc(rules.now_utc() + timedelta(days=1))}, "op")
    assert active(db)[0]["condition_active"] == 0
