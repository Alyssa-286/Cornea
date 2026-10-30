"""Local-demo authentication: env-configured users or a first-run generated admin password.

- ``CORNEASCOPE_USERS`` = comma-separated ``role:username:password`` Audit each settings change.
- If unset, a random password is generated for user ``admin`` (role admin), stored only as a
  salted PBKDF2 hash, and printed ONCE to the server console at first start.
- ``CORNEASCOPE_AUTH_DEMO=1`` books the documented demo password (``CORNEASCOPE_DEMO_PASSWORD``,
  default ``demo``) for admin/operator/viewer accounts. Demo auth is for demonstrations only and
  is labelled in the UI and README. Never ship a production system with these defaults.
- Sessions are bearer tokens; the API is design for localhost / trusted LAN demos over HTTP or
  HTTPS. Plain-HTTP LAN use is documented as insecure in the README.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from .config import ServerSettings
from .db import Database, utcnow

ROLES: tuple[str, ...] = ("admin", "operator", "viewer")
Role = Literal["admin", "operator", "viewer"]
WRITE_ROLES = {"admin", "operator"}
ADMIN_ONLY = {"admin"}


class AuthError(Exception):
    def __init__(self, message: str, status: int = 401):
        super().__init__(message)
        self.status = status


def _hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 200_000).hex()


def ensure_users(db: Database, settings: ServerSettings) -> list[str]:
    """Create/refresh users from env or first-run generation. Returns console messages."""
    messages: list[str] = []
    users = db.query("SELECT username, role FROM users")
    if settings.users_env:
        db.execute("DELETE FROM users")
        count = 0
        for entry in settings.users_env.split(","):
            entry = entry.strip()
            if not entry:
                continue
            role, _, rest = entry.partition(":")
            username, _, password = rest.partition(":")
            role, username, password = role.strip(), username.strip(), password.strip()
            if role not in ROLES or not username or not password:
                messages.append(f"ignored malformed CORNEASCOPE_USERS entry {entry!r} (expected role:username:password)")
                continue
            salt = secrets.token_bytes(16)
            db.execute(
                "INSERT INTO users(username, role, password_salt, password_hash, created_utc) VALUES(?,?,?,?,?)",
                (username, role, salt.hex(), _hash_password(password, salt), utcnow()),
            )
            count += 1
        messages.append(f"configured {count} user(s) from CORNEASCOPE_USERS")
    elif not users:
        generated = secrets.token_urlsafe(12)
        salt = secrets.token_bytes(16)
        db.execute(
            "INSERT INTO users(username, role, password_salt, password_hash, created_utc) VALUES(?,?,?,?,?)",
            ("admin", "admin", salt.hex(), _hash_password(generated, salt), utcnow()),
        )
        messages.append(
            "First run: generated admin user 'admin' with password '" + generated
            + "'. It is shown once; set CORNEASCOPE_USERS to define your own accounts."
        )
    if settings.auth_demo and not db.one("SELECT username FROM users WHERE username = 'demo_admin'"):
        demo_pw = settings.demo_password or "demo"
        for username, role in (("demo_admin", "admin"), ("demo_operator", "operator"), ("demo_viewer", "viewer")):
            salt = secrets.token_bytes(16)
            db.execute(
                "INSERT OR IGNORE INTO users(username, role, password_salt, password_hash, created_utc) VALUES(?,?,?,?,?)",
                (username, role, salt.hex(), _hash_password(demo_pw, salt), utcnow()),
            )
        messages.append("Demo accounts enabled (demo_admin/demo_operator/demo_viewer). FOR DEMONSTRATION ONLY.")
    return messages


def authenticate(db: Database, settings: ServerSettings, username: str, password: str) -> dict[str, Any]:
    row = db.one("SELECT * FROM users WHERE username = ?", (username,))
    if row is None and settings.auth_demo:
        # demo accounts may be recreated if wiped
        ensure_users(db, settings)
        row = db.one("SELECT * FROM users WHERE username = ?", (username,))
    if row is None:
        raise AuthError("Unknown user.", 401)
    check = _hash_password(password, bytes.fromhex(row["password_salt"]))
    if not secrets.compare_digest(check, row["password_hash"]):
        raise AuthError("Incorrect password.", 401)
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(minutes=settings.token_ttl_minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.execute("INSERT INTO sessions(token, username, created_utc, expires_utc) VALUES(?,?,?,?)",
               (token, username, utcnow(), expires))
    db.audit(username, "auth.login", "session", token[:8], {"role": row["role"]})
    return {"token": token, "username": username, "role": row["role"]}


def resolve_token(db: Database, token: str | None) -> dict[str, Any] | None:
    if not token:
        return None
    now = utcnow()
    row = db.one(
        "SELECT u.username, u.role FROM sessions s JOIN users u ON u.username = s.username "
        "WHERE s.token = ? AND s.expires_utc > ?",
        (token, now),
    )
    return dict(row) if row else None


def require_role(user: dict[str, Any] | None, needed: set[str] | None = None) -> dict[str, Any]:
    if user is None:
        raise AuthError("Sign in required.", 401)
    if needed and user["role"] not in needed:
        raise AuthError("Your role does not permit this action.", 403)
    return user


def logout(db: Database, token: str | None) -> None:
    if token:
        db.execute("DELETE FROM sessions WHERE token = ?", (token,))
