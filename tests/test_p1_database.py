"""P1-01 offline tests (do not connect to PostgreSQL or read .env credentials)."""

import unittest
from unittest.mock import patch

from pydantic import ValidationError

from app.db.settings import DatabaseSettings
from app.db.session import DatabaseManager


class P1DatabaseUnitTests(unittest.TestCase):
    def setUp(self):
        self.settings = DatabaseSettings(
            _env_file=None,
            DATABASE_HOST="127.0.0.1",
            DATABASE_NAME="document_rag",
            DATABASE_USER="cdp_app",
            DATABASE_PASSWORD="hello@:/world",
        )

    def test_url_escapes_password(self):
        url = self.settings.build_url()
        self.assertEqual(url.drivername, "postgresql+asyncpg")
        self.assertEqual(url.database, "document_rag")
        self.assertEqual(url.password, "hello@:/world")
        self.assertNotIn("hello@:/world", str(url))
        self.assertNotIn("hello@:/world", repr(url))

    def test_refuses_other_database(self):
        with self.assertRaises(ValidationError):
            DatabaseSettings(
                _env_file=None,
                DATABASE_NAME="dashboard_app_db",
                DATABASE_USER="cdp_app",
                DATABASE_PASSWORD="test",
            )

    def test_requires_password_for_connection(self):
        s = DatabaseSettings(_env_file=None, DATABASE_PASSWORD="")
        with self.assertRaises(ValueError):
            s.build_url()

    def test_safe_summary_excludes_secret(self):
        result = str(self.settings.safe_summary())
        self.assertNotIn("hello@:/world", result)
        self.assertIn("password_configured", result)

    def test_engine_is_lazy_and_configured(self):
        with patch("app.db.session.create_async_engine") as make_engine, patch(
            "app.db.session.async_sessionmaker"
        ) as make_factory:
            db = DatabaseManager(self.settings)
        self.assertIsNotNone(db)
        kwargs = make_engine.call_args.kwargs
        self.assertTrue(kwargs["pool_pre_ping"])
        self.assertFalse(kwargs["echo"])
        self.assertEqual(kwargs["pool_size"], 3)
        self.assertEqual(make_factory.call_args.kwargs["expire_on_commit"], False)


if __name__ == "__main__":
    unittest.main()
