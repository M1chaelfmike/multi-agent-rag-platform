"""V4 S7.0 release security tests for admin session CSRF, rate limiting, rotation, TTL, and proxy hardening."""
from __future__ import annotations

import os
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import model_management
from app.core.config import clear_config_caches


ADMIN_ID = "s7-operator"
ADMIN_TOKEN = "S7_Release_Admin_Token_0123456789_abcdefghijklmnopqrstuvwxyz"
WRONG_TOKEN = "S7_Wrong_Admin_Token_9876543210_zyxwvutsrqponmlkjihgfedcba"
ORIGIN = "http://127.0.0.1:18181"


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(model_management.router, prefix="/api/v1")
    return app


class S7AdminSessionSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_config_caches()
        model_management._ADMIN_SESSIONS.clear()
        model_management._ADMIN_LOGIN_FAILURES.clear()
        from tests.release_identity_fixture import first_run
        self.enterContext(first_run())
        self.app = _make_app()
        from app.api.authentication import get_db_session
        self.app.dependency_overrides[get_db_session] = lambda: None
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        model_management._ADMIN_SESSIONS.clear()
        model_management._ADMIN_LOGIN_FAILURES.clear()
        clear_config_caches()

    def _base_env(self, **extra: str) -> dict[str, str]:
        return {
            "CDP_MODEL_ADMIN_ID": ADMIN_ID,
            "CDP_MODEL_ADMIN_TOKEN": ADMIN_TOKEN,
            "ASSET_BASE_URL": ORIGIN,
            **extra,
        }

    def test_missing_origin_cross_site_fetch_and_bad_referer_rejected_for_cookie_auth(self) -> None:
        with patch.dict(os.environ, self._base_env(), clear=False):
            clear_config_caches()
            # Missing Origin & Referer on login fails closed with 403.
            no_origin = self.client.post("/api/v1/models/admin/session", json={"token": ADMIN_TOKEN})
            self.assertEqual(no_origin.status_code, 403)
            self.assertEqual(no_origin.json()["detail"], "CONSOLE_ORIGIN_REQUIRED")

            # Cross-site Sec-Fetch-Site fails closed even with valid Origin.
            cross_site = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": ORIGIN, "Sec-Fetch-Site": "cross-site"},
            )
            self.assertEqual(cross_site.status_code, 403)
            self.assertEqual(cross_site.json()["detail"], "CONSOLE_ORIGIN_NOT_ALLOWED")

            # Mismatched Referer fails closed.
            bad_referer = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Referer": "https://attacker.example/csrf"},
            )
            self.assertEqual(bad_referer.status_code, 403)
            self.assertEqual(bad_referer.json()["detail"], "CONSOLE_ORIGIN_NOT_ALLOWED")

            # Valid same-origin login succeeds.
            ok = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"},
            )
            self.assertEqual(ok.status_code, 200)

            # Cookie-authenticated write without Origin/Referer is rejected BEFORE touching DB/model verify.
            verify_no_origin = self.client.post(
                f"/api/v1/models/{uuid4()}/verify",
                json={"request_id": str(uuid4())},
            )
            self.assertEqual(verify_no_origin.status_code, 403)
            self.assertEqual(verify_no_origin.json()["detail"], "ORIGIN_DENIED")

            # Cookie-authenticated logout without Origin is rejected.
            logout_no_origin = self.client.delete("/api/v1/models/admin/session")
            self.assertEqual(logout_no_origin.status_code, 403)
            self.assertEqual(logout_no_origin.json()["detail"], "CONSOLE_ORIGIN_REQUIRED")

            # Machine credentials cannot authorize model verification.
            with patch("app.api.model_management.directory.verify", new=AsyncMock(return_value={"ok": True})) as verify_mock:
                bearer_verify = self.client.post(
                    f"/api/v1/models/{uuid4()}/verify",
                    json={"request_id": str(uuid4())},
                    headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
                )
                self.assertEqual(bearer_verify.status_code, 403)
                verify_mock.assert_not_awaited()

    def test_untrusted_x_forwarded_proto_ignored_and_https_asset_url_matches_logout_cookie(self) -> None:
        # On plain HTTP deployment, forged X-Forwarded-Proto must NOT toggle Secure flag.
        with patch.dict(os.environ, self._base_env(), clear=False):
            clear_config_caches()
            login = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": ORIGIN, "X-Forwarded-Proto": "https"},
            )
            self.assertEqual(login.status_code, 200)
            self.assertNotIn("secure", login.headers.get("set-cookie", "").lower())

        # On HTTPS deployment (ASSET_BASE_URL=https://...), both login and logout set Secure.
        https_origin = "https://studio.internal"
        with patch.dict(os.environ, self._base_env(ASSET_BASE_URL=https_origin), clear=False):
            clear_config_caches()
            https_client = TestClient(self.app)
            login = https_client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": https_origin},
            )
            self.assertEqual(login.status_code, 200)
            self.assertIn("secure", login.headers.get("set-cookie", "").lower())
            logout = https_client.delete(
                "/api/v1/models/admin/session",
                headers={"Origin": https_origin},
            )
            self.assertEqual(logout.status_code, 200)
            self.assertIn("secure", logout.headers.get("set-cookie", "").lower())

    def test_login_rate_limit_blocks_brute_force_and_recovers_after_window(self) -> None:
        with patch.dict(os.environ, self._base_env(), clear=False):
            clear_config_caches()
            clock = [1000.0]
            with patch("app.api.model_management.monotonic", side_effect=lambda: clock[0]):
                for _ in range(model_management.ADMIN_LOGIN_MAX_FAILURES):
                    res = self.client.post(
                        "/api/v1/models/admin/session",
                        json={"token": WRONG_TOKEN},
                        headers={"Origin": ORIGIN},
                    )
                    self.assertEqual(res.status_code, 401)
                blocked = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(blocked.status_code, 429)
                self.assertEqual(blocked.json()["detail"], "MODEL_ADMIN_RATE_LIMITED")
                self.assertIn("retry-after", blocked.headers)
                self.assertEqual(blocked.headers.get("cache-control"), "no-store")

                # Advancing past the sliding window permits valid login again.
                clock[0] += model_management.ADMIN_LOGIN_WINDOW_SECONDS + 1.0
                recovered = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(recovered.status_code, 200)

    def test_session_rotation_idle_and_absolute_ttl_operator_rotation_and_disable_wipe(self) -> None:
        with patch.dict(os.environ, self._base_env(), clear=False):
            clear_config_caches()
            clock = [5000.0]
            with patch("app.api.model_management.time", side_effect=lambda: clock[0]):
                first = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(first.status_code, 200)
                first_sid = self.client.cookies.get(model_management.ADMIN_SESSION_COOKIE)
                self.assertIsNotNone(first_sid)
                with model_management._session_store() as (sessions, _, identity):
                    self.assertIn(identity(first_sid), sessions)
                    self.assertNotIn(first_sid, sessions)

                # Re-login rotates session ID and removes old session ID immediately.
                second = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(second.status_code, 200)
                second_sid = self.client.cookies.get(model_management.ADMIN_SESSION_COOKIE)
                self.assertNotEqual(first_sid, second_sid)
                with model_management._session_store() as (sessions, _, identity):
                    self.assertNotIn(identity(first_sid), sessions)
                    self.assertIn(identity(second_sid), sessions)

                # Activity within idle window refreshes idle expiry.
                clock[0] += model_management.ADMIN_SESSION_IDLE_TTL_SECONDS - 60.0
                alive = self.client.get("/api/v1/models/admin/session")
                self.assertTrue(alive.json()["authenticated"])

                # Exceeding idle TTL expires session even before absolute TTL.
                clock[0] += model_management.ADMIN_SESSION_IDLE_TTL_SECONDS + 1.0
                idle_expired = self.client.get("/api/v1/models/admin/session")
                self.assertFalse(idle_expired.json()["authenticated"])

                # Re-login and exceed absolute TTL even with frequent activity.
                relogin = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(relogin.status_code, 200)
                clock[0] += model_management.ADMIN_SESSION_TTL_SECONDS + 1.0
                abs_expired = self.client.get("/api/v1/models/admin/session")
                self.assertFalse(abs_expired.json()["authenticated"])

                # Operator ID rotation invalidates active sessions immediately.
                relogin2 = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(relogin2.status_code, 200)
                with patch.dict(os.environ, {"CDP_MODEL_ADMIN_ID": "other-operator"}, clear=False):
                    rotated_op = self.client.get("/api/v1/models/admin/session")
                    self.assertFalse(rotated_op.json()["authenticated"])

                # Disabling management clears all active sessions.
                relogin3 = self.client.post(
                    "/api/v1/models/admin/session",
                    json={"token": ADMIN_TOKEN},
                    headers={"Origin": ORIGIN},
                )
                self.assertEqual(relogin3.status_code, 200)
                with model_management._session_store() as (sessions, _, _):
                    self.assertTrue(sessions)
                with patch.dict(os.environ, {"CDP_MODEL_ADMIN_ID": ""}, clear=False):
                    disabled = self.client.get("/api/v1/models/admin/session")
                    self.assertTrue(disabled.json()["configured"])
                    self.assertFalse(disabled.json()["authenticated"])
                    with model_management._session_store() as (sessions, _, _):
                        self.assertFalse(sessions)
                self.assertFalse(self.client.get("/api/v1/models/admin/session").json()["authenticated"])

    def test_admin_reads_enforce_no_store_cache_control(self) -> None:
        with patch.dict(os.environ, self._base_env(), clear=False):
            clear_config_caches()

            class _FakeConn:
                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

            class _FakeEngine:
                def connect(self):
                    return _FakeConn()

            class _FakeDb:
                engine = _FakeEngine()

            with patch("app.api.model_management.get_database_manager", return_value=_FakeDb()), \
                 patch("app.api.model_management.directory.require_registry", new=AsyncMock()), \
                 patch("app.api.model_management.directory.read_events", new=AsyncMock(return_value=[])), \
                 patch("app.api.model_management.directory.list_models", new=AsyncMock(return_value=[])):
                from tests.release_identity_fixture import human_client, sign_in
                self.app.dependency_overrides[model_management.management_settings] = lambda: object()
                client = self.enterContext(human_client(self.app))
                denied = client.get("/api/v1/models", headers={"Authorization": f"Bearer {ADMIN_TOKEN}"})
                self.assertEqual(denied.status_code, 401)
                sign_in(client)
                events_res = client.get(
                    f"/api/v1/models/{uuid4()}/events",
                    headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
                )
                self.assertEqual(events_res.status_code, 200)
                self.assertEqual(events_res.headers.get("cache-control"), "no-store")

                hidden_res = client.get(
                    "/api/v1/models?include_hidden=true",
                    headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
                )
                self.assertEqual(hidden_res.status_code, 200)
                self.assertEqual(hidden_res.headers.get("cache-control"), "no-store")


if __name__ == "__main__":
    unittest.main()
