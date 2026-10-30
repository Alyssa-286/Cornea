"""Local-demo authentication: environment-configured users, PBKDF2 hashes, bearer sessions.

There are no built-in default accounts. Users exist only when CS_<ROLE>_USER / CS_<ROLE>_PASSWORD
are supplied (see .env.example; scripts/setup_app.ps1 generates random passwords).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from datetime import datetime, timedelta, timezone

from .config import UserSpec
from .db import Database, utcnow

ROLES = ("viewer", "operator", "admin")
ROLE_RANK = {r: i for i, r in enumerate(ROLES)}
WEAK_PASSWORDS = {"admin", "password", "operator", "viewer", "changeme", "123456", "letmein", "corneascope"}
MIN_PASSWORD_LENGTH = 10
PBKDF2_ROUNDS = 200_000


class AuthError(Exception):
    pass


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), PBKDF2_ROUNDS)
    return salt, digest.hex()


def password_problem(spec: UserSpec) -> str:
    if len(spec.password) < MIN_PASSWORD_LENGTH:
        return f"password for {spec.role} must be at least {MIN_PASSWORD_LENGTH} characters"
    if spec.password.lower() in WEAK_PASSWORDS or spec.password.lower() == spec.username.lower():
        return f"password for {spec.role} is a known weak/default value"
    return ""


def sync_users(db: Database, specs: list[UserSpec]) -> list[str]:
    """Create/refresh env-configured users; deactivate env users no longer configured."""
    problems: list[str] = []
    configured: set[str] = set()
    for spec in specs:
        issue = password_problem(spec)
        if issue:
            problems.append(issue)
            continue
        configured.add(spec.username)
        existing = db.one("SELECT * FROM users WHERE username = ?", (spec.username,))
        if existing and hash_password(spec.password, existing["salt"])[1] == existing["password_hash"] and existing["role"] == spec.role:
            if not existing["active"]:
                db.execute("UPDATE users SET active = 1 WHERE username = ?", (spec.username,))
            continue
        salt, digest = hash_password(spec.password)
        db.execute(
            "INSERT INTO users(username, role, salt, password_hash, source, active) VALUES(?,?,?,?, 'env', 1) "
            "ON CONFLICT(username) DO UPDATE SET role=excluded.role, salt=excluded.salt, "
            "password_hash=excluded.password_hash, active=1",
            (spec.username, spec.role, salt, digest),
        )
        db.execute("DELETE FROM sessions WHERE username = ?", (spec.username,))
    for row in db.query("SELECT username FROM users WHERE source = 'env' AND active = 1"):
        if row["username"] not in configured:
            db.execute("UPDATE users SET active = 0 WHERE username = ?", (row["username"],))
            db.execute("DELETE FROM sessions WHERE username = ?", (row["username"],))
    return problems


class LoginThrottle:
    """At most ``limit`` failed attempts per key within ``window`` seconds."""

    def __init__(self, limit: int = 5, window: float = 300.0):
        self.limit, self.window = limit, window
        self._fails: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def blocked(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [t for t in self._fails.get(key, []) if now - t < self.window]
            self._fails[key] = recent
            return len(recent) >= self.limit

    def fail(self, key: str) -> None:
        with self._lock:
            self._fails.setdefault(key, []).append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def login(db: Database, username: str, password: str, hours: float) -> dict:
    user = db.one("SELECT * FROM users WHERE username = ? AND active = 1", (username,))
    dummy_salt = "00" * 16
    salt = user["salt"] if user else dummy_salt
    _, digest = hash_password(password, salt)
    if not user or not hmac.compare_digest(digest, user["password_hash"]):
        raise AuthError("Invalid username or password")
    token = secrets.token_urlsafe(32)
    expires = (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    db.execute("DELETE FROM sessions WHERE expires_utc < ?", (utcnow(),))
    db.execute("INSERT INTO sessions(token_hash, username, created_utc, expires_utc) VALUES(?,?,?,?)",
               (_token_hash(token), username, utcnow(), expires))
    db.audit(username, "auth.login", "user", username)
    return {"token": token, "username": username, "role": user["role"], "expires_utc": expires}


def logout(db: Database, token: str) -> None:
    db.execute("DELETE FROM sessions WHERE token_hash = ?", (_token_hash(token),))


def resolve_token(db: Database, token: str) -> dict | None:
    row = db.one(
        "SELECT u.username, u.role, s.expires_utc FROM sessions s JOIN users u ON u.username = s.username "
        "WHERE s.token_hash = ? AND u.active = 1",
        (_token_hash(token),),
    )
    if not row or row["expires_utc"] < utcnow():
        return None
    return row


def has_role(user: dict, minimum: str) -> bool:
    return ROLE_RANK.get(user.get("role", ""), -1) >= ROLE_RANK[minimum]


def new_sensor_key() -> tuple[str, str]:
    key = "csk_" + secrets.token_urlsafe(24)
    return key, _token_hash(key)


def sensor_key_hash(key: str) -> str:
    return _token_hash(key)
