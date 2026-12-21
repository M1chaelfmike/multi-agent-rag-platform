"""V4 S6 backend tests for same-origin Model Center admin sessions and retrieval search defaults."""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import model_dispatch, model_management
from app.core.config import Settings, clear_config_caches
from app.services.retrieval_binding import default_retrieval


ADMIN_ID = "s6-operator"
ADMIN_TOKEN = "S6_Admin_Token_0123456789_abcdefghijklmnopqrstuvwxyz"
OTHER_TOKEN = "S6_Other_Token_9876543210_zyxwvutsrqponmlkjihgfedcba"


def _make_app() -> FastAPI:
    app = FastAPI()
    app.include_router(model_management.router, prefix="/api/v1")
    app.include_router(model_dispatch.router, prefix="/api/v1")
    return app


class S6ModelAdminSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        from app.db.bootstrap_store import BootstrapStore

        self.enterContext(patch.dict(os.environ, {"CDP_DATABASE_BOOTSTRAP": "1"}))
        isolated = BootstrapStore(Path(self.enterContext(TemporaryDirectory())))
        self.enterContext(patch("app.db.bootstrap_runtime.bootstrap_store", return_value=isolated))
        clear_config_caches()
        model_management._ADMIN_SESSIONS.clear()
        model_management._ADMIN_LOGIN_FAILURES.clear()
        self.app = _make_app()
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        model_management._ADMIN_SESSIONS.clear()
        model_management._ADMIN_LOGIN_FAILURES.clear()
        clear_config_caches()

    def test_admin_session_reports_disabled_when_unconfigured(self) -> None:
        with patch.dict(os.environ, {"ASSET_BASE_URL": "http://127.0.0.1:18181"}, clear=False):
            clear_config_caches()
            os.environ.pop("CDP_MODEL_ADMIN_ID", None)
            os.environ.pop("CDP_MODEL_ADMIN_TOKEN", None)
            os.environ.pop("CDP_MODEL_ADMIN_TOKEN_FILE", None)
            os.environ.pop("CDP_SECRETS_DIR", None)
            res = self.client.get("/api/v1/models/admin/session")
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("cache-control"), "no-store")
            self.assertEqual(
                res.json(),
                {"configured": True, "authenticated": False, "actor": None, "auth_mode": None},
            )
            login = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": "http://127.0.0.1:18181"},
            )
            self.assertEqual(login.status_code, 403)
            self.assertEqual(login.json()["detail"], "BOOTSTRAP_OPERATOR_DISABLED")

    def test_admin_session_lifecycle_httponly_cookie_and_origin_enforcement(self) -> None:
        env = {
            "CDP_MODEL_ADMIN_ID": ADMIN_ID,
            "CDP_MODEL_ADMIN_TOKEN": ADMIN_TOKEN,
            "ASSET_BASE_URL": "http://127.0.0.1:18181",
        }
        with patch.dict(os.environ, env, clear=False):
            clear_config_caches()
            status_before = self.client.get("/api/v1/models/admin/session")
            self.assertEqual(status_before.status_code, 200)
            self.assertEqual(
                status_before.json(),
                {"configured": True, "authenticated": False, "actor": None, "auth_mode": None},
            )

            # Wrong origin rejected even with valid token.
            bad_origin = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": "https://evil.example"},
            )
            self.assertEqual(bad_origin.status_code, 403)
            self.assertEqual(bad_origin.json()["detail"], "CONSOLE_ORIGIN_NOT_ALLOWED")

            # Wrong token rejected with 401.
            bad_token = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": OTHER_TOKEN},
                headers={"Origin": "http://127.0.0.1:18181"},
            )
            self.assertEqual(bad_token.status_code, 401)
            self.assertEqual(bad_token.json()["detail"], "BOOTSTRAP_AUTH_REQUIRED")

            # Valid login sets HttpOnly SameSite=Strict cookie and never echoes token.
            login = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": "http://127.0.0.1:18181"},
            )
            self.assertEqual(login.status_code, 200)
            self.assertEqual(login.headers.get("cache-control"), "no-store")
            self.assertEqual(
                login.json(),
                {"configured": True, "authenticated": True, "actor": ADMIN_ID, "auth_mode": "session"},
            )
            self.assertNotIn(ADMIN_TOKEN, login.text)
            set_cookie = login.headers.get("set-cookie", "").lower()
            self.assertIn("cdp_model_admin_session=", set_cookie)
            self.assertIn("httponly", set_cookie)
            self.assertIn("samesite=strict", set_cookie)
            self.assertIn("path=/api/v1", set_cookie)

            # Session authenticates subsequent same-origin requests.
            status_after = self.client.get(
                "/api/v1/models/admin/session",
                headers={"Origin": "http://127.0.0.1:18181"},
            )
            self.assertEqual(status_after.status_code, 200)
            self.assertEqual(status_after.json()["authenticated"], True)
            self.assertEqual(status_after.json()["auth_mode"], "session")

            # Rotating the admin token immediately invalidates existing browser sessions.
            with patch.dict(os.environ, {"CDP_MODEL_ADMIN_TOKEN": OTHER_TOKEN}, clear=False):
                rotated = self.client.get(
                    "/api/v1/models/admin/session",
                    headers={"Origin": "http://127.0.0.1:18181"},
                )
                self.assertEqual(rotated.json()["authenticated"], False)

            # Re-login and explicit logout clears session.
            relogin = self.client.post(
                "/api/v1/models/admin/session",
                json={"token": ADMIN_TOKEN},
                headers={"Origin": "http://127.0.0.1:18181"},
            )
            self.assertEqual(relogin.status_code, 200)
            previous = self.client.cookies.get(model_management.ADMIN_SESSION_COOKIE)
            logout = self.client.delete(
                "/api/v1/models/admin/session",
                headers={"Origin": "http://127.0.0.1:18181"},
            )
            self.assertEqual(logout.status_code, 200)
            self.assertEqual(logout.json()["authenticated"], False)
            after_logout = self.client.get("/api/v1/models/admin/session")
            self.assertEqual(after_logout.json()["authenticated"], False)
            self.client.cookies.set(model_management.ADMIN_SESSION_COOKIE, previous)
            replay = self.client.get("/api/v1/models/admin/session")
            self.assertFalse(replay.json()["authenticated"])

    def test_bearer_auth_remains_fully_compatible(self) -> None:
        env = {
            "CDP_MODEL_ADMIN_ID": ADMIN_ID,
            "CDP_MODEL_ADMIN_TOKEN": ADMIN_TOKEN,
        }
        with patch.dict(os.environ, env, clear=False):
            res = self.client.get(
                "/api/v1/models/admin/session",
                headers={"Authorization": f"Bearer {ADMIN_TOKEN}"},
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(
                res.json(),
                {"configured": True, "authenticated": True, "actor": ADMIN_ID, "auth_mode": "bearer"},
            )


class S6RetrievalDefaultsSearchConfigTests(unittest.IsolatedAsyncioTestCase):
    async def test_default_retrieval_exposes_s5_search_defaults_and_limits(self) -> None:
        settings = Settings(
            _env_file=None,
            CDP_SEARCH_DEFAULT_MODE="hybrid",
            CDP_SEARCH_CANDIDATE_TOP_K=16,
            CDP_SEARCH_KEYWORD_TOP_K=14,
            CDP_SEARCH_FINAL_TOP_K=6,
            CDP_RRF_K=45,
            CDP_SEARCH_MAX_CANDIDATE_TOP_K=40,
            CDP_SEARCH_MAX_KEYWORD_TOP_K=35,
            CDP_SEARCH_MAX_FINAL_TOP_K=15,
            CDP_SEARCH_MAX_QUERY_CHARS=4096,
            CDP_RERANK_MAX_CANDIDATES=30,
        )
        with patch("app.services.retrieval_binding.choose_pair", new=AsyncMock(side_effect=model_management.directory.DirectoryError("MODEL_DEFAULT_REQUIRED", 422))):
            data = await default_retrieval(conn=object(), settings=settings)
        self.assertEqual(data["provider"], settings.CDP_RETRIEVAL_DEFAULT_PROVIDER)
        self.assertEqual(
            data["search"],
            {
                "default_mode": "hybrid",
                "candidate_top_k": 16,
                "keyword_top_k": 14,
                "final_top_k": 6,
                "rrf_k": 45,
                "max_candidate_top_k": 40,
                "max_keyword_top_k": 35,
                "max_final_top_k": 15,
                "max_query_chars": 4096,
                "rerank_max_candidates": 30,
            },
        )


if __name__ == "__main__":
    unittest.main()
