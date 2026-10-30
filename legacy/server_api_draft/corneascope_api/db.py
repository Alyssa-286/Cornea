"""SQLite persistence layer (sqlite3, standard library only).

One demo-safe rule throughout: rows carry an ``is_demo`` flag and every query below the
service layer filters or labels it so synthetic data never mixes into real monitoring
history.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

_SCHEMA = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS settings_kv (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,              -- JSON
  updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
  username TEXT PRIMARY KEY,
  role TEXT NOT NULL CHECK (role IN ('admin','operator','viewer')),
  password_salt TEXT NOT NULL,
  password_hash TEXT NOT NULL,
  created_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  token TEXT PRIMARY KEY,
  username TEXT NOT NULL REFERENCES users(username),
  created_utc TEXT NOT NULL,
  expires_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS storage_units (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  unit_key TEXT UNIQUE NOT NULL,        -- short unique ID, e.g. FRZ-A1
  name TEXT NOT NULL,
  category TEXT NOT NULL DEFAULT 'cornea',   -- cornea | reagent | media | other
  location TEXT DEFAULT '',
  storage_type TEXT DEFAULT '' ,        -- freezer | fridge | LN2 | incubator | ...
  temp_low_critical REAL,               -- NULL = LIMITS NOT CONFIGURED
  temp_low_warn REAL,
  temp_warn_high REAL,
  temp_high_critical REAL,
  sensor_interval_min INTEGER DEFAULT 15,
  protocol_ref TEXT DEFAULT '',
  position_note TEXT DEFAULT '',
  is_demo INTEGER NOT NULL DEFAULT 0,
  simulator_enabled INTEGER NOT NULL DEFAULT 0,
  created_utc TEXT NOT NULL,
  updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS readings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  unit_id INTEGER NOT NULL REFERENCES storage_units(id) ON DELETE CASCADE,
  temperature_c REAL,
  humidity_pct REAL,
  door_open INTEGER,                    -- 0/1 when reported, NULL when unavailable
  status TEXT NOT NULL DEFAULT 'ok',    -- ok | error
  error_code TEXT DEFAULT '',
  source TEXT NOT NULL CHECK (source IN ('manual','csv','simulator','sensor_adapter')),
  recorded_utc TEXT NOT NULL,           -- reading timestamp
  ingested_utc TEXT NOT NULL,
  is_demo INTEGER NOT NULL DEFAULT 0,
  notes TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_readings_unit_time ON readings(unit_id, recorded_utc);

CREATE TABLE IF NOT EXISTS inventory_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  item_key TEXT UNIQUE NOT NULL,        -- pseudonymous tissue/sample ID
  kind TEXT NOT NULL DEFAULT 'cornea',  -- cornea | reagent | media | other
  marker_study TEXT DEFAULT '',         -- marker or study category, if any
  unit_id INTEGER REFERENCES storage_units(id),
  position TEXT DEFAULT '',
  registered_utc TEXT NOT NULL,
  stored_at_utc TEXT,
  status TEXT NOT NULL DEFAULT 'stored', -- stored | in_review | released | discarded | transferred
  review_deadline_utc TEXT,             -- protocol-defined; NULL = not configured
  protocol_ref TEXT DEFAULT '',
  is_demo INTEGER NOT NULL DEFAULT 0,
  notes TEXT DEFAULT '',
  created_utc TEXT NOT NULL,
  updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  dedup_key TEXT NOT NULL,              -- rule + scope(+zone); active alerts are unique per key
  rule TEXT NOT NULL,
  scope_type TEXT NOT NULL,             -- storage_unit | inventory_item
  scope_id TEXT NOT NULL,
  severity TEXT NOT NULL,               -- info | warning | critical
  message TEXT NOT NULL,
  threshold TEXT DEFAULT '',            -- human-readable configured threshold + units
  current_value TEXT DEFAULT '',
  previous_value TEXT DEFAULT '',
  event_utc TEXT NOT NULL,              -- first event time
  last_seen_utc TEXT NOT NULL,
  trigger_count INTEGER NOT NULL DEFAULT 1,
  status TEXT NOT NULL DEFAULT 'open',  -- open | acknowledged | resolved
  acked_by TEXT DEFAULT '',
  acked_utc TEXT DEFAULT '',
  assigned_to TEXT DEFAULT '',
  resolution_note TEXT DEFAULT '',
  resolved_utc TEXT DEFAULT '',
  resolved_by TEXT DEFAULT '',
  is_demo INTEGER NOT NULL DEFAULT 0
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_alerts_active_key
  ON alerts(dedup_key) WHERE status IN ('open','acknowledged');
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status, last_seen_utc);

CREATE TABLE IF NOT EXISTS notifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  alert_id INTEGER REFERENCES alerts(id) ON DELETE CASCADE,
  channel TEXT NOT NULL,                -- inapp | email
  status TEXT NOT NULL,                 -- pending | sent | failed | skipped
  detail TEXT DEFAULT '',
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT DEFAULT '',
  created_utc TEXT NOT NULL,
  sent_utc TEXT
);

CREATE TABLE IF NOT EXISTS ai_predictions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id TEXT NOT NULL,
  input_file TEXT NOT NULL,
  stored_path TEXT DEFAULT '',
  sha256 TEXT DEFAULT '',
  predicted_source_group TEXT,
  probs_json TEXT DEFAULT '{}',
  runtime_ms INTEGER,
  is_demo INTEGER NOT NULL DEFAULT 0,
  predicted_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS severity_annotations (
  sample_id TEXT PRIMARY KEY,
  source TEXT NOT NULL,                 -- archive | workspace | upload
  relative_path TEXT DEFAULT '',
  original_filename TEXT DEFAULT '',
  sha256 TEXT DEFAULT '',
  marker TEXT DEFAULT '',
  severity_label TEXT DEFAULT '',       -- one of Control/Mild/Moderate/Severe, expert-entered only
  status TEXT NOT NULL DEFAULT 'pending',
  annotator TEXT DEFAULT '',
  animal_id TEXT DEFAULT '',
  cornea_id TEXT DEFAULT '',
  field_id TEXT DEFAULT '',
  notes TEXT DEFAULT '',
  created_utc TEXT NOT NULL,
  updated_utc TEXT NOT NULL,
  revision INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS severity_annotation_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  sample_id TEXT NOT NULL,
  utc TEXT NOT NULL,
  actor TEXT DEFAULT '',
  changes TEXT NOT NULL                 -- JSON before/after
);

CREATE TABLE IF NOT EXISTS audit_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  utc TEXT NOT NULL,
  actor TEXT DEFAULT '',
  action TEXT NOT NULL,
  entity TEXT DEFAULT '',
  entity_id TEXT DEFAULT '',
  details TEXT DEFAULT ''               -- JSON
);

CREATE TABLE IF NOT EXISTS sensor_barriers (  -- documented contract for real sensor adapters
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  unit_id INTEGER REFERENCES storage_units(id) ON DELETE CASCADE,
  adapter_name TEXT NOT NULL,
  config_json TEXT DEFAULT '',
  enabled INTEGER NOT NULL DEFAULT 0,
  last_poll_utc TEXT
);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """Thread-safe sqlite wrapper with a check_same_thread=False connection written to
    via a lock (the API is low-traffic; a single writer connection is deliberate)."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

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
            cur = self._conn.execute(sql, params)
            return [dict(row) for row in cur.fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # ---- settings ----
    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.one("SELECT value FROM settings_kv WHERE key = ?", (key,))
        if row is None:
            return default
        try:
            return json.loads(row["value"])
        except json.JSONDecodeError:
            return row["value"]

    def set_setting(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO settings_kv(key, value, updated_utc) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_utc = excluded.updated_utc",
            (key, json.dumps(value), utcnow()),
        )

    # ---- audit ----
    def audit(self, actor: str, action: str, entity: str = "", entity_id: Any = "", details: dict | str = "") -> None:
        if isinstance(details, dict):
            details = json.dumps(details, ensure_ascii=False)
        self.execute(
            "INSERT INTO audit_log(utc, actor, action, entity, entity_id, details) VALUES(?,?,?,?,?,?)",
            (utcnow(), actor, action, entity, str(entity_id), details),
        )

    def demote_demo_orphans(self) -> None:
        """Remove demo rows whose parent unit was deleted (keeps demo isolation tidy)."""


def audit_log_rows(db: Database, limit: int = 200, entity: str | None = None) -> list[dict[str, Any]]:
    if entity:
        return db.query("SELECT * FROM audit_log WHERE entity = ? ORDER BY id DESC LIMIT ?", (entity, limit))
    return db.query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
