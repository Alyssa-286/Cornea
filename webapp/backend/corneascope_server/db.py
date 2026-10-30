"""SQLite persistence (standard-library sqlite3, one serialised connection).

Demo isolation is enforced in the schema itself: simulator readings must be demo rows, and
demo readings can only belong to demo units (trigger). The audit log is append-only (triggers
reject UPDATE and DELETE).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS settings_kv (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_utc TEXT NOT NULL,
  updated_by TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS users (
  username TEXT PRIMARY KEY,
  role TEXT NOT NULL CHECK (role IN ('admin','operator','viewer')),
  salt TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  source TEXT NOT NULL DEFAULT 'env',
  active INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS sessions (
  token_hash TEXT PRIMARY KEY,
  username TEXT NOT NULL REFERENCES users(username) ON DELETE CASCADE,
  created_utc TEXT NOT NULL,
  expires_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS storage_units (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  unit_code TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  category TEXT NOT NULL DEFAULT 'cornea',
  location TEXT NOT NULL DEFAULT '',
  storage_type TEXT NOT NULL DEFAULT '',
  lower_limit_c REAL,
  upper_limit_c REAL,
  warn_low_c REAL,
  warn_high_c REAL,
  excursion_minutes REAL,
  expected_interval_min REAL NOT NULL DEFAULT 15,
  protocol_ref TEXT NOT NULL DEFAULT '',
  limits_note TEXT NOT NULL DEFAULT '',
  door_monitoring INTEGER NOT NULL DEFAULT 0,
  sensor_key_hash TEXT NOT NULL DEFAULT '',
  simulator_enabled INTEGER NOT NULL DEFAULT 0,
  is_demo INTEGER NOT NULL DEFAULT 0,
  active INTEGER NOT NULL DEFAULT 1,
  notes TEXT NOT NULL DEFAULT '',
  created_utc TEXT NOT NULL,
  updated_utc TEXT NOT NULL,
  CHECK (simulator_enabled = 0 OR is_demo = 1)
);

CREATE TABLE IF NOT EXISTS readings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  unit_id INTEGER NOT NULL REFERENCES storage_units(id) ON DELETE CASCADE,
  temperature_c REAL,
  door_open INTEGER CHECK (door_open IS NULL OR door_open IN (0,1)),
  sensor_status TEXT NOT NULL DEFAULT 'ok' CHECK (sensor_status IN ('ok','error')),
  error_code TEXT NOT NULL DEFAULT '',
  source TEXT NOT NULL CHECK (source IN ('manual','csv','simulator','sensor')),
  recorded_utc TEXT NOT NULL,
  ingested_utc TEXT NOT NULL,
  entered_by TEXT NOT NULL DEFAULT '',
  import_batch TEXT NOT NULL DEFAULT '',
  note TEXT NOT NULL DEFAULT '',
  is_demo INTEGER NOT NULL DEFAULT 0,
  CHECK (source <> 'simulator' OR is_demo = 1),
  CHECK (sensor_status = 'error' OR temperature_c IS NOT NULL)
);
CREATE INDEX IF NOT EXISTS idx_readings_unit_time ON readings(unit_id, recorded_utc);

CREATE TRIGGER IF NOT EXISTS readings_demo_isolation
BEFORE INSERT ON readings
WHEN NEW.is_demo <> (SELECT is_demo FROM storage_units WHERE id = NEW.unit_id)
BEGIN
  SELECT RAISE(ABORT, 'demo/real isolation: reading demo flag must match its unit');
END;

CREATE TABLE IF NOT EXISTS inventory_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  item_code TEXT NOT NULL UNIQUE,
  category TEXT NOT NULL DEFAULT 'cornea',
  marker_study TEXT NOT NULL DEFAULT '',
  unit_id INTEGER REFERENCES storage_units(id) ON DELETE SET NULL,
  position TEXT NOT NULL DEFAULT '',
  registered_utc TEXT NOT NULL,
  stored_utc TEXT,
  status TEXT NOT NULL DEFAULT 'registered',
  deadline_utc TEXT,
  review_due_utc TEXT,
  protocol_ref TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT '',
  is_demo INTEGER NOT NULL DEFAULT 0,
  created_utc TEXT NOT NULL,
  updated_utc TEXT NOT NULL,
  updated_by TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dedup_key TEXT NOT NULL,
  rule TEXT NOT NULL,
  scope_type TEXT NOT NULL CHECK (scope_type IN ('storage_unit','inventory_item')),
  unit_id INTEGER,
  item_id INTEGER,
  severity TEXT NOT NULL CHECK (severity IN ('info','warning','critical')),
  title TEXT NOT NULL,
  message TEXT NOT NULL,
  threshold_text TEXT NOT NULL DEFAULT '',
  current_value TEXT NOT NULL DEFAULT '',
  previous_value TEXT NOT NULL DEFAULT '',
  reading_id INTEGER,
  event_utc TEXT NOT NULL,
  last_triggered_utc TEXT NOT NULL,
  occurrences INTEGER NOT NULL DEFAULT 1,
  suppressed_repeats INTEGER NOT NULL DEFAULT 0,
  condition_active INTEGER NOT NULL DEFAULT 1,
  recovered_utc TEXT,
  status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open','acknowledged','investigating','resolved')),
  acknowledged_by TEXT NOT NULL DEFAULT '',
  acknowledged_utc TEXT,
  assigned_to TEXT NOT NULL DEFAULT '',
  resolution TEXT NOT NULL DEFAULT '',
  resolved_by TEXT NOT NULL DEFAULT '',
  resolved_utc TEXT,
  is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_one_active
  ON alerts(dedup_key) WHERE status <> 'resolved';

CREATE TABLE IF NOT EXISTS alert_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  alert_id INTEGER NOT NULL REFERENCES alerts(id) ON DELETE CASCADE,
  utc TEXT NOT NULL,
  actor TEXT NOT NULL,
  event TEXT NOT NULL,
  detail TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS notifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  alert_id INTEGER REFERENCES alerts(id) ON DELETE CASCADE,
  channel TEXT NOT NULL,
  recipient TEXT NOT NULL DEFAULT '',
  status TEXT NOT NULL CHECK (status IN ('pending','sent','failed','skipped')),
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT NOT NULL DEFAULT '',
  created_utc TEXT NOT NULL,
  last_attempt_utc TEXT,
  sent_utc TEXT,
  is_demo INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  batch_id TEXT NOT NULL,
  input_name TEXT NOT NULL,
  stored_name TEXT NOT NULL DEFAULT '',
  sha256 TEXT NOT NULL DEFAULT '',
  origin TEXT NOT NULL DEFAULT 'upload',
  predicted_group TEXT NOT NULL,
  probabilities TEXT NOT NULL,
  runtime_ms REAL NOT NULL,
  model_id TEXT NOT NULL,
  actor TEXT NOT NULL,
  created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS severity_annotations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  image_ref TEXT NOT NULL,
  image_sha256 TEXT NOT NULL DEFAULT '',
  relative_path TEXT NOT NULL DEFAULT '',
  recorded_marker TEXT NOT NULL DEFAULT '',
  source_folder_group TEXT NOT NULL DEFAULT '',
  duplicate_group TEXT NOT NULL DEFAULT '',
  sample_id TEXT NOT NULL,
  marker TEXT NOT NULL CHECK (marker IN ('PAMR','ZO-1')),
  severity_label TEXT NOT NULL CHECK (severity_label IN ('Control','Mild','Moderate','Severe')),
  animal_donor_id TEXT NOT NULL DEFAULT '',
  specimen_id TEXT NOT NULL DEFAULT '',
  field_of_view_id TEXT NOT NULL DEFAULT '',
  annotator TEXT NOT NULL DEFAULT '',
  notes TEXT NOT NULL DEFAULT '',
  entered_by TEXT NOT NULL,
  created_utc TEXT NOT NULL,
  updated_utc TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  utc TEXT NOT NULL,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  entity TEXT NOT NULL DEFAULT '',
  entity_id TEXT NOT NULL DEFAULT '',
  details TEXT NOT NULL DEFAULT '{}',
  is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_audit_entity ON audit_log(entity, entity_id);

CREATE TRIGGER IF NOT EXISTS audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self.tx() as conn:
            return conn.execute(sql, params)

    def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def scalar(self, sql: str, params: tuple | list = ()) -> Any:
        with self._lock:
            row = self._conn.execute(sql, params).fetchone()
            return row[0] if row else None

    # ------------------------------------------------------------- settings
    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value FROM settings_kv WHERE key = ?", (key,))
        return default if row is None else json.loads(row["value"])

    def set_setting(self, key: str, value: Any, actor: str = "system") -> None:
        self.execute(
            "INSERT INTO settings_kv(key, value, updated_utc, updated_by) VALUES(?,?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_utc=excluded.updated_utc, "
            "updated_by=excluded.updated_by",
            (key, json.dumps(value), utcnow(), actor),
        )

    # ------------------------------------------------------------- audit
    def audit(self, actor: str, action: str, entity: str = "", entity_id: Any = "",
              details: dict | None = None, is_demo: bool = False) -> None:
        self.execute(
            "INSERT INTO audit_log(utc, actor, action, entity, entity_id, details, is_demo) VALUES(?,?,?,?,?,?,?)",
            (utcnow(), actor, action, entity, str(entity_id), json.dumps(details or {}, ensure_ascii=False, default=str),
             1 if is_demo else 0),
        )
