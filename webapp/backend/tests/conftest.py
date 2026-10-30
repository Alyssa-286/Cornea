from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from corneascope_server.config import AppConfig, UserSpec  # noqa: E402
from corneascope_server.db import Database  # noqa: E402

PASSWORDS = {"admin": "test-admin-pass-123", "operator": "test-operator-pass-123", "viewer": "test-viewer-pass-123"}


class NullNotifier:
    def __init__(self):
        self.enqueued = []

    def enqueue(self, alert):
        self.enqueued.append(alert)


@pytest.fixture
def db(tmp_path):
    database = Database(tmp_path / "test.db")
    yield database
    database.close()


@pytest.fixture
def notifier():
    return NullNotifier()


def make_config(tmp_path: Path, **overrides) -> AppConfig:
    users = [UserSpec(f"t_{role}", pw, role) for role, pw in PASSWORDS.items()]
    return AppConfig(data_dir=tmp_path / "data", users=users, scheduler_enabled=False, preload_model=False, **overrides)


def client_for(config: AppConfig, role: str | None = "admin"):
    from fastapi.testclient import TestClient
    from corneascope_server.main import create_app

    client = TestClient(create_app(config))
    client.headers["X-CS-Request"] = "1"
    if role:
        r = client.post("/api/auth/login", json={"username": f"t_{role}", "password": PASSWORDS[role]})
        assert r.status_code == 200, r.text
    return client


@pytest.fixture
def config(tmp_path):
    return make_config(tmp_path)


@pytest.fixture
def admin_client(config):
    with client_for(config, "admin") as c:
        yield c
