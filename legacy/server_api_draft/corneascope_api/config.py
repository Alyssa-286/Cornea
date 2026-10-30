"""Server settings: env-driven, reusing app/corneascope.toml path resolution."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = PROJECT_ROOT / "app"
SRC_DIR = PROJECT_ROOT / "src"


def _ensure_paths() -> None:
    # app/ and src/ must be importable so we reuse the existing, tested packages.
    for candidate in (str(APP_DIR), str(SRC_DIR)):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)


_ensure_paths()


def _load_env_file() -> None:
    """Minimal .env loader for server/.env (no third-party dependency; secrets stay out of source)."""
    path = Path(__file__).resolve().parents[1] / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_env_file()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


@dataclass(frozen=True)
class ServerSettings:
    # Paths (inherited from the app's toml so both UIs read the same artifacts)
    project_root: Path
    app_data_dir: Path
    frontend_dist: Path
    database_path: Path
    uploads_dir: Path
    model_id_hint: str = ""

    # Server behaviour
    port: int = 8000
    host: str = "127.0.0.1"
    scheduler_interval_sec: int = 30
    stale_factor: float = 2.0  # reading is stale after this multiple of the reporting interval
    deadline_warn_hours: int = 24  # inventory deadline "approaching" window

    # Demo control
    demo_simulator_default: bool = False

    # Notification settings (SMTP from environment only; never from source)
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_recipients: str = ""
    smtp_use_tls: bool = True
    max_email_attempts: int = 3

    # Auth
    users_env: str = ""
    auth_demo: bool = False
    demo_password: str = ""
    token_ttl_minutes: int = 720

    @property
    def email_configured(self) -> bool:
        return bool(self.smtp_host and self.smtp_from and self.smtp_recipients)


def load_settings() -> ServerSettings:
    app_data_dir = Path(os.environ.get("CORNEASCOPE_APP_DATA", str(PROJECT_ROOT / "app_data"))).resolve()
    app_data_dir.mkdir(parents=True, exist_ok=True)
    (app_data_dir / "uploads").mkdir(parents=True, exist_ok=True)
    demo_password = os.environ.get("CORNEASCOPE_DEMO_PASSWORD", "")
    users_env = os.environ.get("CORNEASCOPE_USERS", "")
    if demo_password and not users_env:
        # Explicit demo credentials: documented demo accounts only, never a production default.
        os.environ.setdefault("CORNEASCOPE_USERS", "admin:admin:" + demo_password)
        users_env = os.environ["CORNEASCOPE_USERS"]
    return ServerSettings(
        project_root=PROJECT_ROOT,
        app_data_dir=app_data_dir,
        frontend_dist=Path(os.environ.get("CORNEASCOPE_FRONTEND_DIST", str(PROJECT_ROOT / "webui" / "dist"))),
        database_path=app_data_dir / "corneascope.sqlite3",
        uploads_dir=app_data_dir / "uploads",
        port=_env_int("CORNEASCOPE_PORT", 8000),
        host=os.environ.get("CORNEASCOPE_HOST", "127.0.0.1"),
        scheduler_interval_sec=_env_int("CORNEASCOPE_SCHEDULER_INTERVAL", 30),
        stale_factor=float(os.environ.get("CORNEASCOPE_STALE_FACTOR", "2")),
        deadline_warn_hours=_env_int("CORNEASCOPE_DEADLINE_WARN_HOURS", 24),
        demo_simulator_default=_env_bool("CORNEASCOPE_DEMO_SIMULATOR"),
        smtp_host=os.environ.get("CORNEASCOPE_SMTP_HOST", ""),
        smtp_port=_env_int("CORNEASCOPE_SMTP_PORT", 587),
        smtp_user=os.environ.get("CORNEASCOPE_SMTP_USER", ""),
        smtp_password=os.environ.get("CORNEASCOPE_SMTP_PASSWORD", ""),
        smtp_from=os.environ.get("CORNEASCOPE_SMTP_FROM", ""),
        smtp_recipients=os.environ.get("CORNEASCOPE_SMTP_RECIPIENTS", ""),
        smtp_use_tls=_env_bool("CORNEASCOPE_SMTP_TLS", True),
        max_email_attempts=_env_int("CORNEASCOPE_SMTP_MAX_ATTEMPTS", 3),
        users_env=users_env,
        auth_demo=_env_bool("CORNEASCOPE_AUTH_DEMO"),
        demo_password=demo_password,
        token_ttl_minutes=_env_int("CORNEASCOPE_TOKEN_TTL_MINUTES", 720),
    )


@lru_cache(maxsize=1)
def settings() -> ServerSettings:
    return load_settings()


def app_settings():
    """The research-app Settings from app/corneascope (toml-driven artifact paths)."""
    from app.corneascope.config import load_settings as load_app_settings

    return load_app_settings(project_root=PROJECT_ROOT)
