"""Automated S1 Bootstrap security, state-machine, store, and legacy-compat tests."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.api import bootstrap as bootstrap_api
from app.api import model_management
from app.core.config import get_config_bundle, get_settings
from app.db import bootstrap_postgres as postgres
from app.db import bootstrap_runtime as runtime_mod
from app.db.bootstrap_store import BootstrapError, BootstrapStore, Candidate
from app.db.session import get_database_manager
from app.db.settings import get_database_settings
from app.main import app


TEST_ADMIN_TOKEN = "s1-unit-admin-token-0123456789abcdef"


def _clear_caches() -> None:
    get_config_bundle.cache_clear()
    get_settings.cache_clear()
    get_database_settings.cache_clear()
    get_database_manager.cache_clear()
    bootstrap_api.attempts.clear()
    model_management._ADMIN_SESSIONS.clear()
    model_management._ADMIN_LOGIN_FAILURES.clear()
    app.state.database_runtime = runtime_mod.Runtime()


def _sample_candidate(password: str = "s1-secret-value-never-leaked") -> Candidate:
    return Candidate(
        host="pg",
        port=5432,
        database="s1_empty",
        username="s1_app",
        password=password,
        ssl_mode="disable",
    )


class TestV411S1Bootstrap(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory(prefix="s1-bootstrap-unit-")
        self.data_dir = Path(self._tmp.name) / "data"
        self.data_dir.mkdir()
        self._env_patch = patch.dict(
            os.environ,
            {
                "CDP_CONFIG_MODE": "yaml",
                "CDP_CONFIG_PROFILE": "docker",
                "CDP_DATA_DIR": str(self.data_dir),
                "CDP_DATABASE_BOOTSTRAP": "1",
                "CDP_MODEL_ADMIN_ID": "s1-tester",
                "CDP_MODEL_ADMIN_TOKEN": TEST_ADMIN_TOKEN,
                "CDP_ASSET_BASE_URL": "http://127.0.0.1:28194",
                "CDP_SETUP_DATABASE_TARGETS": "pg:5432",
                "CDP_SETUP_DATABASE_NETWORKS": "172.30.94.0/24",
            },
            clear=False,
        )
        self._env_patch.start()
        self._removed_env: dict[str, str] = {}
        for key in ("DATABASE_PASSWORD", "CDP_DATABASE_PASSWORD"):
            if key in os.environ:
                self._removed_env[key] = os.environ.pop(key)
        _clear_caches()

    def tearDown(self):
        asyncio.run(app.state.database_runtime.close())
        for key, value in self._removed_env.items():
            os.environ[key] = value
        self._env_patch.stop()
        _clear_caches()
        self._tmp.cleanup()

    def test_schema_contract_matches_alembic_head(self):
        head, fingerprints = postgres.schema_contract()
        self.assertEqual(head, max(fingerprints))
        self.assertEqual(fingerprints["20261213_0018"], "400d9ea6afe1776f133602378d21f2020f1d13b541e3dacc5f68d932b2d11e57")
        self.assertIn("20261212_0017", fingerprints)
        self.assertIn(head, fingerprints)
        self.assertIn("20261130_0012", fingerprints)
        self.assertIn("20261210_0015", fingerprints)
        self.assertGreaterEqual(len(fingerprints), 16)

    def test_bootstrap_store_commit_lockout_and_fail_closed(self):
        store_dir = Path(self._tmp.name) / "store-only"
        store_dir.mkdir()
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CDP_DATABASE_BOOTSTRAP", None)
            store = BootstrapStore(store_dir)
            self.assertFalse(store.managed)
            self.assertIsNone(store.load())

            os.environ["CDP_DATABASE_BOOTSTRAP"] = "1"
            self.assertTrue(store.managed)
            cand = _sample_candidate("s1-top-secret-pw-999")
            with store.lock():
                store.commit(cand)

            self.assertTrue((store.root / "database.json").is_file())
            self.assertTrue((store.root / "postgres.password").is_file())
            self.assertNotIn("s1-top-secret-pw-999", (store.root / "database.json").read_text(encoding="utf-8"))

            # Even if env flag is later removed, committed bootstrap file keeps managed=True.
            os.environ.pop("CDP_DATABASE_BOOTSTRAP", None)
            self.assertTrue(store.managed)
            loaded = store.load()
            self.assertIsNotNone(loaded)
            target, secret = loaded
            self.assertEqual((target.host, target.port, target.database, target.username), ("pg", 5432, "s1_empty", "s1_app"))
            self.assertEqual(secret.get_secret_value(), "s1-top-secret-pw-999")

            # Re-commit must fail closed with SETUP_LOCKED.
            with self.assertRaisesRegex(BootstrapError, "SETUP_LOCKED"):
                store.commit(cand)

            # Missing password file must fail closed as BOOTSTRAP_INVALID (never fall back to None).
            (store.root / "postgres.password").unlink()
            with self.assertRaisesRegex(BootstrapError, "BOOTSTRAP_INVALID"):
                store.load()

            # Corrupt database.json must also fail closed.
            (store.root / "database.json").write_text("{corrupt", encoding="utf-8")
            with self.assertRaisesRegex(BootstrapError, "BOOTSTRAP_INVALID"):
                store.load()

    def test_no_db_startup_state_gating_and_public_status(self):
        client = TestClient(app)

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        ready = client.get("/ready")
        self.assertEqual(ready.status_code, 503)
        self.assertEqual(ready.headers.get("cache-control"), "no-store")
        self.assertEqual(ready.json()["state"], "SETUP_REQUIRED")
        self.assertIs(ready.json()["database_ready"], False)
        self.assertIs(ready.json()["business_ready"], False)

        status = client.get("/api/v1/setup/status")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.headers.get("cache-control"), "no-store")
        body = status.json()
        self.assertEqual(body["state"], "SETUP_REQUIRED")
        self.assertEqual(body["source"], "bootstrap")
        self.assertIs(body["configured"], False)
        self.assertEqual(body["worker_state"], "waiting_database")
        for forbidden in ("host", "port", "database", "username", "password", "connection"):
            self.assertNotIn(forbidden, body)

        # Business APIs must be gated cleanly before PostgreSQL is ready.
        kb = client.get("/api/v1/knowledge-bases")
        self.assertEqual(kb.status_code, 503)
        self.assertEqual(kb.headers.get("cache-control"), "no-store")
        self.assertEqual(kb.json(), {"detail": {"code": "SETUP_REQUIRED", "state": "SETUP_REQUIRED"}})

        # Admin session endpoint must work without PostgreSQL.
        session = client.get("/api/v1/models/admin/session")
        self.assertEqual(session.status_code, 200)
        self.assertIs(session.json()["configured"], True)
        self.assertIs(session.json()["authenticated"], False)

    def test_setup_auth_csrf_validation_payload_cap_and_rate_limit(self):
        client = TestClient(app)

        # Unauthenticated calls must fail closed with 401.
        self.assertEqual(client.get("/api/v1/setup/database").status_code, 401)
        self.assertEqual(client.post("/api/v1/setup/postgres/test", json={}).status_code, 401)
        self.assertEqual(client.post("/api/v1/setup/postgres/initialize", json={}).status_code, 401)

        # Browser session login without PostgreSQL.
        login = client.post(
            "/api/v1/models/admin/session",
            json={"token": TEST_ADMIN_TOKEN},
            headers={"Origin": "http://127.0.0.1:28194"},
        )
        self.assertEqual(login.status_code, 200)
        self.assertIn(model_management.ADMIN_SESSION_COOKIE, login.cookies)

        # Cross-origin cookie CSRF must be blocked.
        cross_origin = client.post(
            "/api/v1/setup/postgres/test",
            json={"host": "pg", "port": 5432, "database": "s1_empty", "username": "s1_app", "password": "pw", "ssl_mode": "disable"},
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"},
        )
        self.assertEqual(cross_origin.status_code, 403)
        self.assertEqual(cross_origin.json()["detail"], "CONSOLE_ORIGIN_NOT_ALLOWED")

        missing_origin = client.post(
            "/api/v1/setup/postgres/test",
            json={"host": "pg", "port": 5432, "database": "s1_empty", "username": "s1_app", "password": "pw", "ssl_mode": "disable"},
        )
        self.assertEqual(missing_origin.status_code, 403)
        self.assertEqual(missing_origin.json()["detail"], "CONSOLE_ORIGIN_REQUIRED")

        # Invalid input must return 422 SETUP_INPUT_INVALID without reflecting password.
        sentinel_pw = "SentinelPasswordNeverReflect12345"
        bad = client.post(
            "/api/v1/setup/postgres/test",
            json={"host": "bad host!", "port": 5432, "database": "s1_empty", "username": "s1_app", "password": sentinel_pw, "ssl_mode": "disable"},
            headers={"Origin": "http://127.0.0.1:28194"},
        )
        self.assertEqual(bad.status_code, 422)
        self.assertEqual(bad.headers.get("cache-control"), "no-store")
        self.assertEqual(bad.json()["detail"], "SETUP_INPUT_INVALID")
        self.assertNotIn(sentinel_pw, bad.text)

        # Oversized payload (>8192B) must return 413 SETUP_REQUEST_TOO_LARGE.
        oversized = client.post(
            "/api/v1/setup/postgres/test",
            content=("x" * 9000).encode(),
            headers={"Origin": "http://127.0.0.1:28194", "Content-Type": "application/json"},
        )
        self.assertEqual(oversized.status_code, 413)
        self.assertEqual(oversized.json()["detail"], "SETUP_REQUEST_TOO_LARGE")

        # Unapproved target host must be denied by independent DB target policy.
        denied = client.post(
            "/api/v1/setup/postgres/test",
            json={"host": "169.254.169.254", "port": 5432, "database": "s1_empty", "username": "s1_app", "password": "pw", "ssl_mode": "disable"},
            headers={"Origin": "http://127.0.0.1:28194"},
        )
        self.assertEqual(denied.status_code, 200)
        self.assertEqual(denied.json()["state"], "DATABASE_UNREACHABLE")
        self.assertEqual(denied.json()["code"], "DATABASE_TARGET_DENIED")
        self.assertIsNone(denied.json()["proof"])

        # Rate limit: 20 requests/min across setup POSTs -> 21st returns 429.
        bootstrap_api.attempts.clear()
        bearer = {"Authorization": f"Bearer {TEST_ADMIN_TOKEN}"}
        for _ in range(20):
            resp = client.post("/api/v1/setup/postgres/test", content=b"{}", headers=bearer)
            self.assertEqual(resp.status_code, 422)
        limited = client.post("/api/v1/setup/postgres/test", content=b"{}", headers=bearer)
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.json()["detail"], "SETUP_RATE_LIMITED")
        self.assertEqual(limited.headers.get("retry-after"), "60")

    def test_runtime_status_keeps_setup_closed(self):
        store = BootstrapStore(self.data_dir)
        with store.lock():
            store.commit(_sample_candidate("s1-committed-pw"))
        client = TestClient(app)
        for state, version in (("DATABASE_READY", 170011), ("DATABASE_UNREACHABLE", None)):
            inspection = postgres.Inspection(state, server_version=version, identity="private-target")
            app.state.database_runtime.cached = None
            with patch.object(runtime_mod, "check_candidate", AsyncMock(return_value=inspection)):
                response = client.get("/api/v1/setup/status")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertIs(response.json()["database_ready"], version is not None)
                self.assertNotIn("server_version", response.json())
                self.assertNotIn("revision", response.json())
                self.assertNotIn("target_revision", response.json())
                self.assertNotIn("connection", response.json())
                self.assertNotIn("private-target", response.text)
                self.assertEqual(client.get("/api/v1/setup/database").status_code, 403)

    def test_post_commit_lockout_offline_retention_and_settings_lock(self):
        store = BootstrapStore(self.data_dir)
        with store.lock():
            store.commit(_sample_candidate("s1-committed-pw"))

        client = TestClient(app)
        bearer = {"Authorization": f"Bearer {TEST_ADMIN_TOKEN}"}

        # Simulate temporary DB offline AFTER commit: bootstrap config MUST be retained and setup MUST stay locked.
        offline_inspection = postgres.Inspection("DATABASE_UNREACHABLE", "DATABASE_CONNECTION_FAILED")
        with patch.object(postgres, "inspect_read_only", AsyncMock(return_value=offline_inspection)):
            status = client.get("/api/v1/setup/status")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(status.json()["state"], "DATABASE_UNREACHABLE")
            self.assertIs(status.json()["configured"], True)
            self.assertIs(status.json()["database_ready"], False)
            self.assertTrue((store.root / "database.json").is_file())
            self.assertTrue((store.root / "postgres.password").is_file())

            for action in ("test", "initialize"):
                denied = client.post("/api/v1/setup/postgres/" + action, json={}, headers=bearer)
                self.assertEqual(denied.status_code, 403)
                self.assertEqual(denied.json()["detail"], "BOOTSTRAP_OPERATOR_DISABLED")

        # Simulate DB coming back online: status recovers to DATABASE_READY and database settings remain locked in Settings preview.
        ready_inspection = postgres.Inspection("DATABASE_READY", None, "20261210_0015", "reuse", 170011, "s1_empty:1:1:172.30.94.1")
        with patch.object(postgres, "inspect_read_only", AsyncMock(return_value=ready_inspection)):
            app.state.database_runtime.cached = None
            ready = client.get("/ready")
            self.assertEqual(ready.status_code, 200)
            self.assertIs(ready.json()["database_ready"], True)

            db_info = client.get("/api/v1/setup/database", headers=bearer)
            self.assertEqual(db_info.status_code, 403)
            self.assertNotIn("connection", db_info.json())
            self.assertNotIn("s1-committed-pw", db_info.text)

            from tests.release_identity_fixture import human_client, sign_in
            client = self.enterContext(human_client(app))
            sign_in(client)
            preview = client.post(
                "/api/v1/settings/infrastructure/preview",
                json={"revision": "0" * 64, "changes": {"infrastructure.database.host": "other"}},
                headers=bearer,
            )
            self.assertEqual(preview.status_code, 409)
            self.assertEqual(preview.json()["detail"], "BOOTSTRAP_DATABASE_LOCKED")

            restore_preview = client.post(
                "/api/v1/settings/infrastructure/preview",
                json={"revision": "0" * 64, "changes": {}, "history_restores": {"database": "a" * 32}},
                headers=bearer,
            )
            self.assertEqual(restore_preview.status_code, 409)
            self.assertEqual(restore_preview.json()["detail"], "BOOTSTRAP_DATABASE_LOCKED")

    def test_legacy_deployment_mode_unaffected(self):
        legacy_dir = Path(self._tmp.name) / "legacy-data"
        legacy_dir.mkdir()
        with patch.dict(os.environ, {"CDP_DATA_DIR": str(legacy_dir)}, clear=False):
            os.environ.pop("CDP_DATABASE_BOOTSTRAP", None)
            _clear_caches()
            client = TestClient(app)
            status = client.get("/api/v1/setup/status")
            self.assertEqual(status.status_code, 200)
            self.assertEqual(
                status.json(),
                {
                    "state": "DATABASE_READY",
                    "source": "deployment",
                    "configured": True,
                    "database_ready": None,
                    "business_ready": True,
                    "worker_state": "deployment",
                },
            )
            self.assertEqual(client.get("/ready").status_code, 200)
            locked = client.post(
                "/api/v1/setup/postgres/test",
                json={},
                headers={"Authorization": f"Bearer {TEST_ADMIN_TOKEN}"},
            )
            self.assertEqual(locked.status_code, 403)
            self.assertEqual(locked.json()["detail"], "BOOTSTRAP_OPERATOR_DISABLED")


if __name__ == "__main__":
    unittest.main()
