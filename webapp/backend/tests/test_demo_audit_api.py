import csv
import io
import sqlite3
from pathlib import Path

import pytest

from conftest import client_for
from corneascope_server import demo, inventory, rules, storage

LIMITS = dict(lower_limit_c=2.0, upper_limit_c=8.0)


# ---------------------------------------------------------------- demo isolation
def test_simulator_cannot_write_to_real_unit(db, notifier):
    real = storage.create_unit(db, {"unit_code": "REAL-1", "name": "Real", **LIMITS}, "admin")
    with pytest.raises(storage.StorageError):
        storage.add_reading(db, notifier, real["id"], source="simulator", actor="x", temperature_c=5)


def test_schema_blocks_demo_rows_on_real_unit(db):
    real = storage.create_unit(db, {"unit_code": "REAL-1", "name": "Real", **LIMITS}, "admin")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO readings(unit_id, temperature_c, source, recorded_utc, ingested_utc, is_demo) "
                   "VALUES(?, 5, 'manual', ?, ?, 1)", (real["id"], rules.fmt_utc(rules.now_utc()), rules.fmt_utc(rules.now_utc())))
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO readings(unit_id, temperature_c, source, recorded_utc, ingested_utc, is_demo) "
                   "VALUES(?, 5, 'simulator', ?, ?, 0)", (real["id"], rules.fmt_utc(rules.now_utc()), rules.fmt_utc(rules.now_utc())))


def test_demo_seed_scenario_reset_preserves_real_data(db, notifier):
    real = storage.create_unit(db, {"unit_code": "REAL-1", "name": "Real", "expected_interval_min": 5, **LIMITS}, "admin")
    storage.add_reading(db, notifier, real["id"], source="manual", actor="op", temperature_c=9.5)
    inventory.create(db, notifier, {"item_code": "REAL-CX-1"}, "op")
    real_alerts = db.scalar("SELECT COUNT(*) FROM alerts WHERE is_demo = 0")
    assert real_alerts == 1

    summary = demo.seed(db, notifier, "admin")
    assert summary["units"] == 5
    assert db.scalar("SELECT COUNT(*) FROM readings WHERE is_demo = 1 AND source <> 'simulator'") == 0
    assert all(u["unit_code"].startswith("DEMO-") for u in db.query("SELECT unit_code FROM storage_units WHERE is_demo = 1"))
    with pytest.raises(demo.DemoError):
        demo.trigger_scenario(db, notifier, real["id"], "above_upper", "op")
    hs = db.one("SELECT * FROM storage_units WHERE unit_code = 'DEMO-HS-01'")
    demo.trigger_scenario(db, notifier, hs["id"], "above_upper", "op")
    demo_alert = db.one("SELECT * FROM alerts WHERE unit_id = ? AND rule = 'above_upper_bound'", (hs["id"],))
    assert demo_alert["is_demo"] == 1
    statuses = {u["unit_code"]: u["status"] for u in storage.list_units(db)}
    assert statuses["DEMO-OC-01"] == "unknown"   # LIMITS NOT CONFIGURED
    assert statuses["DEMO-RG-01"] == "unknown"   # stale
    assert statuses["DEMO-FZ-01"] == "unknown"   # never reported
    assert statuses["DEMO-HS-02"] == "warning"
    assert statuses["DEMO-HS-01"] == "critical"
    assert demo.simulator_tick(db, notifier) >= 0

    demo.reset(db, "admin")
    assert db.scalar("SELECT COUNT(*) FROM storage_units WHERE is_demo = 1") == 0
    assert db.scalar("SELECT COUNT(*) FROM readings WHERE is_demo = 1") == 0
    assert db.scalar("SELECT COUNT(*) FROM alerts WHERE is_demo = 1") == 0
    assert db.scalar("SELECT COUNT(*) FROM storage_units WHERE is_demo = 0") == 1
    assert db.scalar("SELECT COUNT(*) FROM readings WHERE is_demo = 0") == 1
    assert db.scalar("SELECT COUNT(*) FROM inventory_items WHERE is_demo = 0") == 1
    assert db.scalar("SELECT COUNT(*) FROM alerts WHERE is_demo = 0") == real_alerts


def test_real_item_cannot_go_in_demo_unit(db, notifier):
    demo.seed(db, notifier, "admin")
    hs = db.one("SELECT id FROM storage_units WHERE unit_code = 'DEMO-HS-01'")
    with pytest.raises(inventory.InventoryError):
        inventory.create(db, notifier, {"item_code": "REAL-CX-9", "unit_id": hs["id"]}, "op")


# ---------------------------------------------------------------- audit log
def test_audit_log_is_append_only(db):
    db.audit("me", "test.action", "thing", 1, {"a": 1})
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("UPDATE audit_log SET actor = 'someone else'")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("DELETE FROM audit_log")


def test_meaningful_actions_are_audited(db, notifier):
    unit = storage.create_unit(db, {"unit_code": "A-1", "name": "A", **LIMITS}, "admin")
    storage.add_reading(db, notifier, unit["id"], source="manual", actor="op", temperature_c=5)
    it = inventory.create(db, notifier, {"item_code": "CX-1"}, "op")
    inventory.update(db, notifier, it["id"], {"status": "in_storage"}, "op")
    actions = [r["action"] for r in db.query("SELECT action FROM audit_log ORDER BY id")]
    for expected in ("unit.create", "reading.manual", "inventory.create", "inventory.status_change"):
        assert expected in actions


# ---------------------------------------------------------------- API: auth, roles, CSRF, exports, settings
def test_login_required_and_roles(config):
    with client_for(config, None) as anon:
        assert anon.get("/api/units").status_code == 401
        assert anon.post("/api/auth/login", json={"username": "t_admin", "password": "wrong-password"}).status_code == 401
    with client_for(config, "viewer") as viewer:
        assert viewer.get("/api/units").status_code == 200
        r = viewer.post("/api/units", json={"unit_code": "X-1", "name": "x"})
        assert r.status_code == 403
    with client_for(config, "operator") as op:
        assert op.post("/api/units", json={"unit_code": "X-1", "name": "x"}).status_code == 403
        assert op.put("/api/settings/monitoring", json={"stale_factor": 3}).status_code == 403


def test_csrf_header_required(config):
    with client_for(config, "admin") as c:
        del c.headers["X-CS-Request"]
        assert c.post("/api/units", json={"unit_code": "X-1", "name": "x"}).status_code == 403


def test_no_users_without_env_credentials(tmp_path):
    from corneascope_server.config import AppConfig, UserSpec
    cfg = AppConfig(data_dir=tmp_path / "d", users=[UserSpec("admin", "admin", "admin")], scheduler_enabled=False, preload_model=False)
    with client_for(cfg, None) as c:
        health = c.get("/api/health").json()
        assert health["auth_configured"] is False and health["auth_problems"]


def test_api_unit_reading_alert_flow(admin_client):
    c = admin_client
    unit = c.post("/api/units", json={"unit_code": "API-1", "name": "Fridge", "expected_interval_min": 5}).json()
    assert unit["status"] == "unknown" and "LIMITS NOT CONFIGURED" in unit["reason"]
    unit = c.patch(f"/api/units/{unit['id']}", json={"lower_limit_c": 2, "upper_limit_c": 8, "protocol_ref": "SOP-1"}).json()
    assert unit["limits_configured"]
    assert c.post(f"/api/units/{unit['id']}/readings", json={"temperature_c": "warm"}).status_code == 422
    r = c.post(f"/api/units/{unit['id']}/readings", json={"temperature_c": 12.5}).json()
    assert r["alert_actions"]
    alert = c.get("/api/alerts").json()[0]
    assert alert["rule"] == "above_upper_bound"
    assert c.post(f"/api/alerts/{alert['id']}/action", json={"action": "acknowledge", "note": "on it"}).json()["status"] == "acknowledged"
    detail = c.get(f"/api/alerts/{alert['id']}").json()
    assert detail["readings"] and [e["event"] for e in detail["events"]] == ["created", "acknowledged"]
    assert any(n["channel"] == "inapp" for n in detail["notifications"])
    dash = c.get("/api/dashboard").json()
    assert dash["counts"]["units"] == 1 and dash["counts"]["active_alerts"] == 1


def test_sensor_ingest_contract(admin_client):
    c = admin_client
    unit = c.post("/api/units", json={"unit_code": "SNS-1", "name": "Sensor fridge", "lower_limit_c": 2, "upper_limit_c": 8}).json()
    assert c.post("/api/ingest/readings", json={"unit_code": "SNS-1", "temperature_c": 5}).status_code == 401
    key = c.post(f"/api/units/{unit['id']}/sensor-key").json()["sensor_key"]
    r = c.post("/api/ingest/readings", json={"unit_code": "SNS-1", "temperature_c": 5.1}, headers={"X-Sensor-Key": key})
    assert r.status_code == 200
    readings = c.get(f"/api/units/{unit['id']}/readings").json()
    assert readings[-1]["source"] == "sensor"


def test_inventory_crud_search_and_csv_export(admin_client):
    c = admin_client
    unit = c.post("/api/units", json={"unit_code": "INV-1", "name": "Fridge"}).json()
    created = c.post("/api/inventory", json={"item_code": "CX-0001", "category": "cornea", "marker_study": "PAMR",
                                             "unit_id": unit["id"], "position": "S1", "status": "in_storage"}).json()
    c.post("/api/inventory", json={"item_code": "RG-0001", "category": "reagent"})
    assert c.post("/api/inventory", json={"item_code": "John Smith"}).status_code == 400
    assert c.post("/api/inventory", json={"item_code": "CX-0002", "status": "transplant-ready"}).status_code == 400
    c.patch(f"/api/inventory/{created['id']}", json={"status": "under_review", "notes": "check"})
    detail = c.get(f"/api/inventory/{created['id']}").json()
    assert [h["action"] for h in detail["history"]][:2] == ["inventory.update", "inventory.create"]
    assert len(c.get("/api/inventory", params={"q": "CX-"}).json()) == 1
    assert len(c.get("/api/inventory", params={"category": "reagent"}).json()) == 1
    export = c.get("/api/inventory/export.csv")
    assert export.status_code == 200 and "attachment" in export.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(export.text)))
    assert {r["item_code"] for r in rows} == {"CX-0001", "RG-0001"}
    assert rows[0].keys() >= {"item_code", "unit_code", "status", "deadline_utc", "is_demo"}


def test_settings_validation_and_audit(admin_client):
    c = admin_client
    assert c.put("/api/settings/monitoring", json={"stale_factor": 0}).status_code == 400
    assert c.put("/api/settings/demo", json={"thresholds": {"lower_limit_c": 9, "upper_limit_c": 2}}).status_code == 400
    assert c.put("/api/settings/monitoring", json={"stale_factor": 3}).json()["stale_factor"] == 3
    audit = c.get("/api/audit", params={"action": "settings"}).json()
    assert audit and audit[0]["entity_id"] == "monitoring"


def test_reports_separate_demo_and_real(admin_client):
    c = admin_client
    c.post("/api/demo/seed")
    real = c.get("/api/reports/readings.csv").text
    demo_csv = c.get("/api/reports/readings.csv", params={"demo_only": True}).text
    assert "DEMO-" not in real
    assert "DEMO-HS-01" in demo_csv and ",simulator," in demo_csv


def test_unhandled_errors_hide_details(config, monkeypatch):
    from fastapi.testclient import TestClient
    from corneascope_server.main import create_app

    def boom(*a, **k):
        raise RuntimeError("secret path C:/private/thing")

    monkeypatch.setattr(storage, "list_units", boom)
    with TestClient(create_app(config), raise_server_exceptions=False) as c:
        c.headers["X-CS-Request"] = "1"
        c.post("/api/auth/login", json={"username": "t_viewer", "password": "test-viewer-pass-123"})
        r = c.get("/api/units")
        assert r.status_code == 500 and "secret" not in r.text and "Traceback" not in r.text
        assert "reference" in r.json()["detail"]
