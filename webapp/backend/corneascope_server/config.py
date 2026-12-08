"""Runtime configuration from environment variables (and an optional local .env file).

Secrets (user passwords, SMTP password) are read only from the environment / the git-ignored
``webapp/backend/.env``. Nothing secret has a default value in source code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
WEBAPP_DIR = BACKEND_DIR.parent
PROJECT_ROOT = WEBAPP_DIR.parent


def load_dotenv(path: Path) -> None:
    """Minimal KEY=VALUE loader; existing environment variables always win."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class UserSpec:
    username: str
    password: str
    role: str


@dataclass
class AppConfig:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = WEBAPP_DIR / "data"
    db_path: Path | None = None
    frontend_dist: Path = WEBAPP_DIR / "frontend" / "dist"
    users: list[UserSpec] = field(default_factory=list)
    session_hours: float = 12.0
    scheduler_interval_s: float = 30.0
    scheduler_enabled: bool = True
    preload_model: bool = True
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""
    smtp_starttls: bool = True
    max_upload_mb: int = 25
    max_batch_images: int = 200
    # Overrides used by tests to simulate a missing model bundle.
    bundle_dirs_override: tuple[Path, ...] | None = None
    export_zip_override: Path | None = None
    # Override used by tests to point the Nucleus module at a different (or missing) bundle.
    nucleus_bundle_override: Path | None = None
    nucleus_ai_bundle_override: Path | None = None  # tests: point the four-class AI severity bundle elsewhere

    @property
    def database(self) -> Path:
        return self.db_path or (self.data_dir / "corneascope.db")

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def smtp_configured(self) -> bool:
        return bool(self.smtp_host and self.smtp_from)


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load_config(env_file: Path | None = None) -> AppConfig:
    load_dotenv(env_file or BACKEND_DIR / ".env")
    users = []
    for role in ("admin", "operator", "viewer"):
        name = os.environ.get(f"CS_{role.upper()}_USER", "").strip()
        password = os.environ.get(f"CS_{role.upper()}_PASSWORD", "")
        if name and password:
            users.append(UserSpec(name, password, role))
    data_dir = Path(os.environ.get("CS_DATA_DIR", WEBAPP_DIR / "data")).resolve()
    return AppConfig(
        data_dir=data_dir,
        users=users,
        session_hours=float(os.environ.get("CS_SESSION_HOURS", "12")),
        scheduler_interval_s=float(os.environ.get("CS_SCHEDULER_INTERVAL_S", "30")),
        scheduler_enabled=_flag("CS_SCHEDULER_ENABLED", True),
        preload_model=_flag("CS_PRELOAD_MODEL", True),
        smtp_host=os.environ.get("CS_SMTP_HOST", ""),
        smtp_port=int(os.environ.get("CS_SMTP_PORT", "587")),
        smtp_user=os.environ.get("CS_SMTP_USER", ""),
        smtp_password=os.environ.get("CS_SMTP_PASSWORD", ""),
        smtp_from=os.environ.get("CS_SMTP_FROM", ""),
        smtp_starttls=_flag("CS_SMTP_STARTTLS", True),
    )
