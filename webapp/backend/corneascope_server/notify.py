"""Notification delivery with a persistent delivery log and bounded retries.

Implemented channels:
- ``inapp``  — the alert is written to the in-app feed (the UI polls it; the browser shows a
  system notification only while the app is open and permission was granted).
- ``email``  — SMTP using CS_SMTP_* environment variables. Skipped (and logged) when not configured.

Not implemented: SMS, pager, hospital alerting systems, Web Push to a closed app. New channels
implement :class:`Channel` and are registered in :meth:`Notifier.channels`.
"""

from __future__ import annotations

import logging
import smtplib
import threading
from email.message import EmailMessage
from typing import Protocol

from .config import AppConfig
from .db import Database, utcnow
from .settings_store import get_section

log = logging.getLogger("corneascope.notify")
SEVERITY_RANK = {"info": 0, "warning": 1, "critical": 2}


class Channel(Protocol):
    name: str

    def send(self, alert: dict, recipient: str) -> None: ...


class EmailChannel:
    name = "email"

    def __init__(self, config: AppConfig):
        self.config = config

    def send(self, alert: dict, recipient: str) -> None:
        cfg = self.config
        msg = EmailMessage()
        demo = "[DEMO] " if alert.get("is_demo") else ""
        msg["Subject"] = f"{demo}CorneaScope {alert['severity'].upper()} alert #{alert['id']}: {alert['title']}"
        msg["From"] = cfg.smtp_from
        msg["To"] = recipient
        msg.set_content(
            f"{alert['message']}\n\nRule: {alert['rule']}\nThreshold: {alert['threshold_text']}\n"
            f"Current: {alert['current_value']}\nEvent (UTC): {alert['event_utc']}\n\n"
            + ("DEMO DATA — NOT LIVE SENSOR DATA\n" if alert.get("is_demo") else "")
            + "RESEARCH MVP — NOT VALIDATED FOR CLINICAL OR OPERATIONAL RELIANCE\n"
        )
        with smtplib.SMTP(cfg.smtp_host, cfg.smtp_port, timeout=15) as smtp:
            if cfg.smtp_starttls:
                smtp.starttls()
            if cfg.smtp_user:
                smtp.login(cfg.smtp_user, cfg.smtp_password)
            smtp.send_message(msg)


class Notifier:
    def __init__(self, db: Database, config: AppConfig):
        self.db = db
        self.config = config
        self.channels: dict[str, Channel] = {"email": EmailChannel(config)}
        self._lock = threading.Lock()
        self.async_delivery = True  # tests switch this off to deliver deterministically

    def _kick(self) -> None:
        if self.async_delivery:
            threading.Thread(target=self.deliver_pending, name="notify-deliver", daemon=True).start()

    def enqueue(self, alert: dict) -> None:
        settings = get_section(self.db, "notifications")
        now = utcnow()
        demo = alert.get("is_demo", 0)
        self.db.execute(
            "INSERT INTO notifications(alert_id, channel, recipient, status, attempts, created_utc, sent_utc, is_demo) "
            "VALUES(?, 'inapp', 'all signed-in users', 'sent', 1, ?, ?, ?)", (alert["id"], now, now, demo))
        if not settings["email_enabled"]:
            return
        if SEVERITY_RANK[alert["severity"]] < SEVERITY_RANK[settings["email_min_severity"]]:
            return
        recipients = settings["email_recipients"]
        if not self.config.smtp_configured or not recipients:
            reason = "SMTP not configured (set CS_SMTP_HOST and CS_SMTP_FROM)" if not self.config.smtp_configured else "no e-mail recipients configured"
            self.db.execute(
                "INSERT INTO notifications(alert_id, channel, recipient, status, last_error, created_utc, is_demo) "
                "VALUES(?, 'email', ?, 'skipped', ?, ?, ?)", (alert["id"], ",".join(recipients), reason, now, demo))
            return
        for recipient in recipients:
            self.db.execute(
                "INSERT INTO notifications(alert_id, channel, recipient, status, created_utc, is_demo) VALUES(?, 'email', ?, 'pending', ?, ?)",
                (alert["id"], recipient, now, demo))
        self._kick()

    def deliver_pending(self) -> int:
        """Attempt every pending delivery once; returns the number attempted."""
        if not self._lock.acquire(blocking=False):
            return 0
        try:
            max_attempts = get_section(self.db, "notifications")["max_attempts"]
            rows = self.db.query("SELECT * FROM notifications WHERE status = 'pending' ORDER BY id LIMIT 50")
            for row in rows:
                alert = self.db.one("SELECT * FROM alerts WHERE id = ?", (row["alert_id"],))
                channel = self.channels.get(row["channel"])
                attempts = row["attempts"] + 1
                if alert is None or channel is None:
                    self.db.execute("UPDATE notifications SET status='failed', attempts=?, last_error=?, last_attempt_utc=? WHERE id=?",
                                    (attempts, "alert or channel missing", utcnow(), row["id"]))
                    continue
                try:
                    channel.send(alert, row["recipient"])
                except Exception as exc:  # delivery errors are recorded, never raised to the API
                    status = "failed" if attempts >= max_attempts else "pending"
                    error = f"{type(exc).__name__}: {exc}"[:300]
                    log.warning("notification %s attempt %s failed: %s", row["id"], attempts, error)
                    self.db.execute("UPDATE notifications SET status=?, attempts=?, last_error=?, last_attempt_utc=? WHERE id=?",
                                    (status, attempts, error, utcnow(), row["id"]))
                else:
                    self.db.execute("UPDATE notifications SET status='sent', attempts=?, last_error='', last_attempt_utc=?, sent_utc=? WHERE id=?",
                                    (attempts, utcnow(), utcnow(), row["id"]))
            return len(rows)
        finally:
            self._lock.release()

    def retry(self, notification_id: int) -> None:
        self.db.execute("UPDATE notifications SET status='pending', attempts=0 WHERE id=? AND status='failed'", (notification_id,))
        self._kick()
