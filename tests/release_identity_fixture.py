"""Offline HTTP fixtures for the current V5 human and first-run session contracts."""
from contextlib import contextmanager
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from app.api import authentication as auth
from app.db.bootstrap_store import BootstrapStore
from app.services.authentication import PrincipalContext

ORIGIN = "https://testserver"


@contextmanager
def human_client(app, *, role="SUPER_ADMIN"):
    """Keep the real HTTPS / CSRF, session lookup and SA role dependency in the path."""
    principal = PrincipalContext(uuid4(), 1, role=role, employee_id="fixture-admin")
    session = object()

    async def authenticate(db, cookie, *, allow_initial):
        assert allow_initial is True
        assert db is session
        return principal if cookie == "fixture-session" else None

    with patch.dict(app.dependency_overrides, {auth.get_db_session: lambda: session}), \
         patch.object(auth, "authenticate", authenticate), \
         TestClient(app, base_url=ORIGIN, headers={"Origin": ORIGIN, "X-CDP-CSRF": "1"}) as client:
        yield client


def sign_in(client):
    client.cookies.set(auth.COOKIE, "fixture-session")


@contextmanager
def first_run():
    with TemporaryDirectory() as tmp, patch.dict(os.environ, {"CDP_DATABASE_BOOTSTRAP": "1"}), \
         patch("app.db.bootstrap_runtime.bootstrap_store", return_value=BootstrapStore(Path(tmp))):
        yield
