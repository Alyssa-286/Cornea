"""Notification adapters: in-app, browser (frontend), optional SMTP email, future SMS/hospital.

Email is configured ONLY through environment variables (see README). Every delivery attempt is
logged in the notifications table with status/retries/last_error. The frontend shows in-app alerts
immediately and raises browser notifications when permission was granted; background-push to a
phone while the app is closed is NOT implemented and is never claimed.
"""

from __future__ import annotations

import smtplib
from email.message import EmailMessage
from typing import Any

from .config import ServerSettings
from .db import Database, utcnow


def queue_notification(db: Database, alert: dict[str, Any], channel: str = "inapp") -> int:
    cur = db.execute(
        "INSERT INTO notifications(alert_id, channel, status, detail, created_utc) VALUES(?,?,?,?,?)",
        (alert["id"], channel, "pending", alert["message"], utcnow()),
    )
    return cur.lastrowid


def _email_subject(alert: dict[str, Any]) -> str:
    demo = " [DEMO DATA]" if alert.get("is_demo") else ""
    return f"[CorneaScope{demo}] {alert['severity'].upper()} alert: {alert['rule']}"


def _email_body(alert: dict[str, Any]) -> str:
    lines = [
        f"Alert: {alert['message']}",
        f"Rule: {alert['rule']}",
        f"Scope: {alert['scope_type']} {alert['scope_id']}",
        f"Severity: {alert['severity']}",
        f"Threshold: {alert.get('threshold', '')}",
        f"Current: {alert.get('current_value', '')}  Previous: {alert.get('previous_value', '')}",
        f"Event time (UTC): {alert['event_utc']}",
    ]
    if alert.get("is_demo"):
        lines.append("This alert comes from DEMO DATA — NOT LIVE SENSOR DATA.")
    lines.append("")
    lines.append("RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE.")
    return "\n".join(lines)


def attempt_email(db: Database, settings: ServerSettings, notification_id: int) -> dict[str, Any]:
    """Try to send one queued email notification. Returns its updated row."""
    row = db.one("SELECT * FROM notifications WHERE id = ?", (notification_id,))
    if not row or row["status"] in {"sent", "skipped"}:
        return row or {}
    alert = db.one("SELECT * FROM alerts WHERE id = ?", (row["alert_id"],))
    if not alert:
        db.execute("UPDATE notifications SET status='skipped', detail='alert gone' WHERE id=?", (notification_id,))
        return db.one("SELECT * FROM notifications WHERE id = ?", (notification_id,))
    if not settings.email_configured:
        db.execute(
            "UPDATE notifications SET status='skipped', attempts=attempts+1, last_error=? WHERE id=?",
            ("SMTP not configured (set CORNEASCOPE_SMTP_* environment variables)", notification_id),
        )
        return db.one("SELECT * FROM notifications WHERE id = ?", (notification_id,))
    try:
        msg = EmailMessage()
        contacts = [address.strip() for address in settings.smtp_recipients.split(",") if address.strip()]
        msg["From"] = settings.smtp_from
        msg["To"] = ", ".join(contacts)
        msg["Subject"] = _email_subject(alert)
        msg.set_content(_email_body(alert))
        with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=15) as client:
            if settings.smtp_use_tls:
                client.starttls()
            if settings.smtp_user:
                client.login(settings.smtp_user, settings.smtp_password)
            client.send_message(msg)
        db.execute(
            "UPDATE notifications SET status='sent', attempts=attempts+1, last_error='', sent_utc=? WHERE id=?",
            (utcnow(), notification_id),
        )
    except Exception as exc:  # noqa: BLE001 - delivery failures surface in the log, never crash the API
        error = f"{type(exc).__name__}: {exc}"
        attempts = row["attempts"] + 1
        db.execute(
            "UPDATE notifications SET attempts=?, last_error=?, status=? WHERE id=?",
            (attempts, error, "failed" if attempts >= settings.max_email_attempts else "pending", notification_id),
        )
    return db.one("SELECT * FROM notifications WHERE id = ?", (notification_id,))


def deliver_for_alert(db: Database, settings: ServerSettings, alert: dict[str, Any]) -> dict[str, Any]:
    """Queue + attempt channels for a newly triggered alert. In-app is immediate by design."""
    queue_notification(db, alert, "inapp")
    row = db.one("SELECT * FROM notifications WHERE alert_id=? AND channel='inapp' ORDER BY id DESC LIMIT 1",
                 (alert["id"],))
    db.execute("UPDATE notifications SET status='sent', sent_utc=? WHERE id=?", (utcnow(), row["id"]))
    if settings.email_configured:
        email_id = queue_notification(db, alert, "email")
        attempt_email(db, settings, email_id)
    return db.one("SELECT * FROM alerts WHERE id = ?", (alert["id"],))


def retry_pending_emails(db: Database, settings: ServerSettings) -> int:
    pending = db.query("SELECT id FROM notifications WHERE channel='email' AND status='pending' LIMIT 10")
    for row in pending:
        attempt_email(db, settings, row["id"])
    return len(pending)
