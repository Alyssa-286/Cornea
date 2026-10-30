"""Pseudonymous cornea / cold-stored item inventory with audited edits and CSV export.

No patient names or health identifiers are collected. Status values describe tracking only
(where an item is in the workflow); nothing here classifies an item as safe, viable or
suitable for transplantation.
"""

from __future__ import annotations

import csv
import io
import re
from typing import Any

from . import alerts, rules
from .db import Database, utcnow
from .settings_store import get_section

ITEM_CODE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,39}$")
FIELDS = ("item_code", "category", "marker_study", "unit_id", "position", "registered_utc", "stored_utc", "status",
          "deadline_utc", "review_due_utc", "protocol_ref", "notes")
EXPORT_FIELDS = ("item_code", "category", "marker_study", "unit_code", "position", "registered_utc", "stored_utc", "status",
                 "deadline_utc", "review_due_utc", "protocol_ref", "notes", "is_demo", "updated_utc", "updated_by")


class InventoryError(ValueError):
    pass


def _ts(value: Any, name: str) -> str | None:
    if value in (None, ""):
        return None
    dt = rules.parse_utc(str(value))
    if dt is None:
        raise InventoryError(f"{name} must be an ISO-8601 timestamp")
    return rules.fmt_utc(dt)


def validate(db: Database, data: dict[str, Any], partial: bool = False) -> dict[str, Any]:
    cfg = get_section(db, "inventory")
    out: dict[str, Any] = {}
    for key in FIELDS:
        if key not in data:
            continue
        value = data[key]
        if key == "item_code":
            value = str(value or "").strip()
            if not ITEM_CODE_RE.match(value):
                raise InventoryError("Tissue/sample ID must be a pseudonymous code of 2–40 letters, digits, '.', '_' or '-'")
        elif key == "category":
            if value not in cfg["categories"]:
                raise InventoryError(f"category must be one of {cfg['categories']}")
        elif key == "status":
            if value not in cfg["statuses"]:
                raise InventoryError(f"status must be one of {cfg['statuses']}")
        elif key == "unit_id":
            if value in (None, ""):
                value = None
            else:
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    raise InventoryError("unit_id must be an integer") from None
                if not db.one("SELECT id FROM storage_units WHERE id = ?", (value,)):
                    raise InventoryError("Storage unit not found")
        elif key.endswith("_utc"):
            value = _ts(value, key)
        else:
            limit = 2000 if key == "notes" else 120
            value = str(value or "").strip()
            if len(value) > limit:
                raise InventoryError(f"{key} must be at most {limit} characters")
        out[key] = value
    if not partial:
        if not out.get("item_code"):
            raise InventoryError("Tissue/sample ID is required")
        out.setdefault("category", cfg["categories"][0])
        out.setdefault("status", cfg["statuses"][0])
        out["registered_utc"] = out.get("registered_utc") or utcnow()
    return out


def _unit_demo(db: Database, unit_id: int | None) -> int | None:
    return None if unit_id is None else db.scalar("SELECT is_demo FROM storage_units WHERE id = ?", (unit_id,))


def create(db: Database, notifier, data: dict[str, Any], actor: str, is_demo: bool = False) -> dict[str, Any]:
    values = validate(db, data)
    if db.one("SELECT id FROM inventory_items WHERE item_code = ?", (values["item_code"],)):
        raise InventoryError(f"ID {values['item_code']} already exists")
    unit_demo = _unit_demo(db, values.get("unit_id"))
    if unit_demo is not None and bool(unit_demo) != is_demo:
        raise InventoryError("Real items cannot be placed in DEMO units (and vice versa)")
    now = utcnow()
    values.update(is_demo=1 if is_demo else 0, created_utc=now, updated_utc=now, updated_by=actor)
    cur = db.execute(f"INSERT INTO inventory_items({', '.join(values)}) VALUES({', '.join('?' * len(values))})", list(values.values()))
    item = get(db, cur.lastrowid)
    db.audit(actor, "inventory.create", "inventory_item", item["id"], {k: item[k] for k in FIELDS}, is_demo)
    alerts.evaluate_item(db, notifier, item)
    return item


def update(db: Database, notifier, item_id: int, data: dict[str, Any], actor: str) -> dict[str, Any]:
    item = get(db, item_id)
    if item is None:
        raise InventoryError("Item not found")
    values = validate(db, data, partial=True)
    if "item_code" in values and values["item_code"] != item["item_code"] and \
            db.one("SELECT id FROM inventory_items WHERE item_code = ?", (values["item_code"],)):
        raise InventoryError(f"ID {values['item_code']} already exists")
    if "unit_id" in values:
        unit_demo = _unit_demo(db, values["unit_id"])
        if unit_demo is not None and bool(unit_demo) != bool(item["is_demo"]):
            raise InventoryError("Real items cannot be placed in DEMO units (and vice versa)")
    changes = {k: {"before": item[k], "after": v} for k, v in values.items() if item[k] != v}
    if not changes:
        return item
    values.update(updated_utc=utcnow(), updated_by=actor)
    db.execute(f"UPDATE inventory_items SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", [*values.values(), item_id])
    action = "inventory.status_change" if set(changes) == {"status"} else "inventory.update"
    db.audit(actor, action, "inventory_item", item_id, changes, bool(item["is_demo"]))
    item = get(db, item_id)
    alerts.evaluate_item(db, notifier, item)
    return item


def get(db: Database, item_id: int) -> dict[str, Any] | None:
    return db.one("SELECT i.*, u.unit_code, u.name AS unit_name FROM inventory_items i "
                  "LEFT JOIN storage_units u ON u.id = i.unit_id WHERE i.id = ?", (item_id,))


def search(db: Database, q: str = "", category: str = "", status: str = "", unit_id: int | None = None,
           include_demo: bool = True, limit: int = 1000) -> list[dict[str, Any]]:
    clauses, params = [], []
    if q:
        clauses.append("(i.item_code LIKE ? OR i.marker_study LIKE ? OR i.position LIKE ? OR i.protocol_ref LIKE ? OR i.notes LIKE ?)")
        params += [f"%{q}%"] * 5
    if category:
        clauses.append("i.category = ?"); params.append(category)
    if status:
        clauses.append("i.status = ?"); params.append(status)
    if unit_id:
        clauses.append("i.unit_id = ?"); params.append(unit_id)
    if not include_demo:
        clauses.append("i.is_demo = 0")
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    rows = db.query(f"SELECT i.*, u.unit_code, u.name AS unit_name FROM inventory_items i LEFT JOIN storage_units u "
                    f"ON u.id = i.unit_id {where} ORDER BY i.is_demo, i.registered_utc DESC LIMIT ?", [*params, limit])
    now = rules.now_utc()
    warn = get_section(db, "alerts")["deadline_warning_hours"]
    terminal = get_section(db, "inventory")["terminal_statuses"]
    for row in rows:
        closed = row["status"] in terminal
        row["deadline_state"] = "" if closed else rules.deadline_state(row["deadline_utc"], warn, now)
        row["review_overdue"] = (not closed) and rules.deadline_state(row["review_due_utc"], 0, now) == "missed"
    return rows


def history(db: Database, item_id: int) -> list[dict[str, Any]]:
    return db.query("SELECT * FROM audit_log WHERE entity = 'inventory_item' AND entity_id = ? ORDER BY id DESC", (str(item_id),))


def to_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=EXPORT_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") if row.get(k) is not None else "" for k in EXPORT_FIELDS})
    return buf.getvalue()
