from datetime import timedelta

import pytest

from corneascope_server import LIMITS_NOT_CONFIGURED, rules, storage
from corneascope_server.rules import Limits

LIMITS = dict(lower_limit_c=2.0, upper_limit_c=8.0, warn_low_c=3.0, warn_high_c=7.0, excursion_minutes=30)


def make_unit(db, code="U-1", **kw):
    return storage.create_unit(db, {"unit_code": code, "name": "Test unit", "expected_interval_min": 5, **kw}, "tester")


# ---------------------------------------------------------------- temperature boundaries
@pytest.mark.parametrize("temp,expected", [
    (8.0, "warning_high"), (8.01, "critical_high"), (2.0, "warning_low"), (1.99, "critical_low"),
    (7.0, "normal"), (3.0, "normal"), (5.0, "normal"), (7.5, "warning_high"),
])
def test_zone_boundaries(temp, expected):
    assert rules.zone(temp, Limits(2.0, 8.0, 3.0, 7.0)) == expected


def test_zone_without_warning_band():
    limits = Limits(2.0, 8.0)
    assert rules.zone(8.0, limits) == "normal"
    assert rules.zone(8.5, limits) == "critical_high"


def test_unconfigured_limits_never_normal():
    unit = {"lower_limit_c": None, "upper_limit_c": None, "expected_interval_min": 5}
    status = rules.unit_status(unit, {"recorded_utc": rules.fmt_utc(rules.now_utc()), "temperature_c": 5.0,
                                      "sensor_status": "ok", "door_open": None}, 2.0, rules.now_utc())
    assert status["status"] == "unknown"
    assert LIMITS_NOT_CONFIGURED in status["reason"]


def test_stale_detection():
    now = rules.now_utc()
    assert not rules.is_stale(rules.fmt_utc(now - timedelta(minutes=9)), 5, 2.0, now)
    assert rules.is_stale(rules.fmt_utc(now - timedelta(minutes=11)), 5, 2.0, now)
    assert rules.is_stale(None, 5, 2.0, now)


def test_stale_reading_is_unknown_not_normal(db):
    unit = make_unit(db, **LIMITS)
    old = rules.fmt_utc(rules.now_utc() - timedelta(hours=2))
    storage.add_reading(db, None, unit["id"], source="manual", actor="t", temperature_c=5.0, recorded_utc=old)
    view = storage.unit_view(db, storage.get_unit(db, unit["id"]))
    assert view["status"] == "unknown" and view["stale"]


def test_never_reported_unit_is_unknown(db):
    unit = make_unit(db, **LIMITS)
    assert storage.unit_view(db, unit)["status"] == "unknown"


def test_sensor_error_is_unknown(db):
    unit = make_unit(db, **LIMITS)
    storage.add_reading(db, None, unit["id"], source="manual", actor="t", sensor_status="error", error_code="E1")
    assert storage.unit_view(db, storage.get_unit(db, unit["id"]))["status"] == "unknown"


def test_fresh_reading_statuses(db):
    unit = make_unit(db, **LIMITS)
    for temp, expected in ((5.0, "normal"), (7.5, "warning"), (9.0, "critical")):
        storage.add_reading(db, None, unit["id"], source="manual", actor="t", temperature_c=temp)
        assert storage.unit_view(db, storage.get_unit(db, unit["id"]))["status"] == expected


# ---------------------------------------------------------------- unit create / edit / validation
def test_create_and_edit_unit(db):
    unit = make_unit(db, location="Lab 1")
    assert unit["lower_limit_c"] is None
    updated = storage.update_unit(db, unit["id"], {**LIMITS, "protocol_ref": "SOP-7", "name": "Renamed"}, "admin")
    assert updated["upper_limit_c"] == 8.0 and updated["name"] == "Renamed" and updated["protocol_ref"] == "SOP-7"
    audit = db.query("SELECT * FROM audit_log WHERE entity = 'storage_unit' ORDER BY id")
    assert [a["action"] for a in audit] == ["unit.create", "unit.update"]
    assert "upper_limit_c" in audit[1]["details"]


@pytest.mark.parametrize("bad", [
    {"lower_limit_c": 8, "upper_limit_c": 2},
    {"lower_limit_c": 2},
    {"lower_limit_c": 2, "upper_limit_c": 8, "warn_high_c": 9},
    {"warn_high_c": 7},
    {"lower_limit_c": -500, "upper_limit_c": 8},
])
def test_invalid_limits_rejected(db, bad):
    with pytest.raises(storage.StorageError):
        make_unit(db, **bad)


def test_duplicate_and_invalid_unit_code(db):
    make_unit(db)
    with pytest.raises(storage.StorageError):
        make_unit(db)
    with pytest.raises(storage.StorageError):
        make_unit(db, code="bad code!")


# ---------------------------------------------------------------- invalid readings
@pytest.mark.parametrize("value", [None, "abc", float("nan"), 1e6, -400])
def test_invalid_temperatures_rejected(db, value):
    unit = make_unit(db, **LIMITS)
    with pytest.raises(storage.StorageError):
        storage.add_reading(db, None, unit["id"], source="manual", actor="t", temperature_c=value)


def test_future_and_malformed_timestamps_rejected(db):
    unit = make_unit(db, **LIMITS)
    with pytest.raises(storage.StorageError):
        storage.add_reading(db, None, unit["id"], source="manual", actor="t", temperature_c=5,
                            recorded_utc=rules.fmt_utc(rules.now_utc() + timedelta(hours=1)))
    with pytest.raises(storage.StorageError):
        storage.add_reading(db, None, unit["id"], source="manual", actor="t", temperature_c=5, recorded_utc="yesterday")


def test_reading_on_unconfigured_unit_is_stored_but_flagged(db, notifier):
    unit = make_unit(db)
    result = storage.add_reading(db, notifier, unit["id"], source="manual", actor="t", temperature_c=5.0)
    assert result["limits_configured"] is False
    assert db.scalar("SELECT COUNT(*) FROM alerts WHERE rule IN ('above_upper_bound','below_lower_bound')") == 0


def test_csv_import_and_rejections(db, notifier):
    unit = make_unit(db, **LIMITS)
    now = rules.now_utc()
    lines = ["timestamp,temperature_c"]
    for i in range(5):
        lines.append(f"{rules.fmt_utc(now - timedelta(minutes=5 * (5 - i)))},{4 + i * 0.1}")
    lines += ["not-a-time,5", f"{rules.fmt_utc(now)},hot"]
    result = storage.import_csv(db, notifier, unit["id"], "\n".join(lines).encode(), "op")
    assert result["accepted"] == 5 and len(result["rejected"]) == 2
    assert {r["source"] for r in db.query("SELECT source FROM readings")} == {"csv"}


def test_csv_import_requires_columns(db, notifier):
    unit = make_unit(db, **LIMITS)
    with pytest.raises(storage.StorageError):
        storage.import_csv(db, notifier, unit["id"], b"a,b\n1,2\n", "op")
