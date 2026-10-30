from corneascope_server import storage
from corneascope_server.config import AppConfig
from corneascope_server.notify import Notifier
from corneascope_server.settings_store import update_section


class FailingChannel:
    name = "email"

    def __init__(self, fail_times):
        self.fail_times, self.sent = fail_times, []

    def send(self, alert, recipient):
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("smtp down")
        self.sent.append((alert["id"], recipient))


def _alert(db, notifier):
    unit = storage.create_unit(db, {"unit_code": "N-1", "name": "N", "lower_limit_c": 2, "upper_limit_c": 8}, "t")
    storage.add_reading(db, notifier, unit["id"], source="manual", actor="t", temperature_c=12)
    return db.one("SELECT * FROM alerts")


def test_inapp_always_and_email_skipped_without_smtp(db, tmp_path):
    notifier = Notifier(db, AppConfig(data_dir=tmp_path))
    update_section(db, "notifications", {"email_enabled": True, "email_recipients": ["lab@example.org"]}, "admin")
    alert = _alert(db, notifier)
    rows = {r["channel"]: r for r in db.query("SELECT * FROM notifications WHERE alert_id = ?", (alert["id"],))}
    assert rows["inapp"]["status"] == "sent"
    assert rows["email"]["status"] == "skipped" and "SMTP not configured" in rows["email"]["last_error"]


def test_email_failure_retry_and_success(db, tmp_path):
    cfg = AppConfig(data_dir=tmp_path, smtp_host="smtp.invalid", smtp_from="cs@example.org")
    notifier = Notifier(db, cfg)
    notifier.async_delivery = False
    channel = FailingChannel(fail_times=10)
    notifier.channels["email"] = channel
    update_section(db, "notifications", {"email_enabled": True, "email_recipients": ["lab@example.org"], "max_attempts": 2}, "admin")
    _alert(db, notifier)
    for _ in range(3):
        notifier.deliver_pending()
    row = db.one("SELECT * FROM notifications WHERE channel = 'email'")
    assert row["status"] == "failed" and row["attempts"] == 2 and "smtp down" in row["last_error"]
    channel.fail_times = 0
    notifier.retry(row["id"])
    notifier.deliver_pending()
    row = db.one("SELECT * FROM notifications WHERE channel = 'email'")
    assert row["status"] == "sent" and channel.sent
