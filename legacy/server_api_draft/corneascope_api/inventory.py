"""Inventory service: corneal tissue records (pseudonymous IDs) plus other cold-stored items.

Never displays or requires patient names or other personal health identifiers. Deadlines,
release and handling rules are only whatever an authorised local protocol configured; nothing
here derives transplant eligibility or viability from storage readings or model output.
"""

from __future__ import annotations

import csv
import io
from typing import Any

from .db import Database, utcnow

ITEM_KINDS = ("cornea", "reagent", "media", "other")
STATUSES = ("stored", "in_review", "released", "discarded", "transferred")


class InventoryError(ValueError):
    pass


def validate_item(values: dict[str, Any], partial: bool = False) -> list[str]:
    problems: list[str] = []
    if "item_key" in values or not partial:
        key = str(values.get("item_key", "")).strip()
        if not key:
            problems.append("item_key (pseudonymous sample ID) is required.")
        elif len(key) > 64 or any(ch in key for ch in ";\"'`\\"):
            problems.append("item_key must be ≤64 characters with no quote/semicolon/backslash characters.")
    kind = values.get("kind")
    if kind is not None and kind not in ITEM_KINDS:
        problems.append(f"kind must be one of {', '.join(ITEM_KINDS)}.")
    status = values.get("status")
    if status is not None and status not in STATUSES:
        problems.append(f"status must be one of {', '.join(STATUSES)}.")
    deadline = values.get("review_deadline_utc")
    if deadline:
        if not th_is_utc(deadline):
            problems.append("review_deadline_utc must be ISO-8601 UTC (YYYY-MM-DDTHH:MM:SSZ).")
    for field in ("marker_study", "position", "protocol_ref", "notes"):
        if field in values and values[field] is None:
            problems.append(f"{field} cannot be null (use an empty string).")
    return problems


def th_is_utc(value: str) -> bool:
    from . import thresholds as th

    return th.parse_utc(value) is not None


def create_item(db: Database, values: dict[str, Any], actor: str, is_demo: bool = False) -> dict[str, Any]:
    problems = validate_item(values)
    if problems:
        raise InventoryError(" ".join(problems))
    if db.one("SELECT id FROM inventory_items WHERE item_key = ?", (values["item_key"],)):
        raise InventoryError(f"item_key {values['item_key']!r} already exists (pseudonymous IDs must be unique).")
    now = utcnow()
    cur = db.execute(
        "INSERT INTO inventory_items(item_key, kind, marker_study, unit_id, position, registered_utc,"
        " stored_at_utc, status, review_deadline_utc, protocol_ref, is_demo, notes, created_utc, updated_utc)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (values["item_key"], values.get("kind", "cornea"), values.get("marker_study", ""),
         values.get("unit_id"), values.get("position", ""), values.get("registered_utc", now),
         values.get("stored_at_utc", ""), values.get("status", "stored"),
         values.get("review_deadline_utc", ""), values.get("protocol_ref", ""),
         1 if is_demo else 0, values.get("notes", ""), now, now),
    )
    item_id = cur.lastrowid
    db.audit(actor, "inventory.created", "inventory_item", item_id, {"item_key": values["item_key"], "demo": is_demo})
    return db.one("SELECT * FROM inventory_items WHERE id = ?", (item_id,))


def update_item(db: Database, item_id: int, values: dict[str, Any], actor: str) -> dict[str, Any]:
    existing = db.one("SELECT * FROM inventory_items WHERE id = ?", (item_id,))
    if not existing:
        raise InventoryError("unknown item.")
    editable = {"item_key", "kind", "marker_study", "unit_id", "position", "status",
                "review_deadline_utc", "protocol_ref", "notes", "stored_at_utc"}
    updates = {k: v for k, v in values.items() if k in editable and v is not None}
    if not updates:
        raise InventoryError("no editable fields supplied.")
    if "item_key" in updates and updates["item_key"] != existing["item_key"]:
        if db.one("SELECT id FROM inventory_items WHERE item_key = ?", (updates["item_key"],)):
            raise InventoryError("item_key already in use.")
    problems = validate_item(updates, partial=True)
    if problems:
        raise InventoryError(" ".join(problems))
    sets, params = [], []
    for key, value in updates.items():
        sets.append(f"{key} = ?")
        params.append(value)
    sets.append("updated_utc = ?")
    params.append(utcnow())
    params.append(item_id)
    db.execute(f"UPDATE inventory_items SET {', '.join(sets)} WHERE id = ?", params)
    db.audit(actor, "inventory.updated", "inventory_item", item_id,
             {"changed": sorted(updates), "demo": bool(existing["is_demo"])})
    return db.one("SELECT * FROM inventory_items WHERE id = ?", (item_id,))


CSV_FIELDS = ("item_key", "kind", "marker_study", "unit_key", "position", "registered_utc",
              "stored_at_utc", "status", "review_deadline_utc", "protocol_ref", "is_demo", "notes")


def export_csv(db: Database, kind: str | None = None, include_demo: bool = True) -> str:
    rows = db.query(
        "SELECT i.*, u.unit_key FROM inventory_items i LEFT JOIN storage_units u ON u.id = i.unit_id"
        " ORDER BY i.registered_utc DESC"
    )
    if not include_demo:
        rows = [r for r in rows if not r["is_demo"]]
    if kind:
        rows = [r for r in rows if r["kind"] == kind]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        row = dict(row)
        row["is_demo"] = "DEMO" if row.get("is_demo") else ""
        writer.writerow(row)
    return buffer.getvalue()
