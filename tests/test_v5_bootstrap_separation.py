"""Offline V5 operator and runtime boundary checks. No live database or providers."""
from contextlib import asynccontextmanager
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from time import time
import secrets
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from app.db import bootstrap_runtime as rt
from app.db.bootstrap_store import BootstrapStore, BootstrapError, Candidate, V5_APP, V5_MIGRATOR


class Separation(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"CDP_DATABASE_BOOTSTRAP": "1"}))
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = BootstrapStore(Path(temp.name))
        self.enterContext(patch.object(rt, "bootstrap_store", return_value=self.store))
        with self.store.lock():
            pass
        self.runtime = rt.Runtime()
        self.app = Candidate(host="127.0.0.1", port=25432, username=V5_APP, database="cdp_v5_dev",
                             password=secrets.token_hex(), ssl_mode="disable")
        directory = Path(temp.name) / "operator"
        directory.mkdir(mode=0o700)
        self.path = directory / "migration.password"
        self.path.write_text(secrets.token_hex(), encoding="ascii")
        self.path.chmod(0o600)
        self.op = self.store.migration_candidate(self.app)
        self.empty = rt.postgres.Inspection("DATABASE_EMPTY", action="initialize", identity="test")
        self.proof = self.runtime.operator_proof(self.app, self.op, self.empty, int(time()) + 60)
        self.conn = AsyncMock()
        self.calls = []

        @asynccontextmanager
        async def transaction(candidate):
            self.calls.append(candidate.username)
            yield self.conn

        self.enterContext(patch.object(rt, "_migration_transaction", transaction))
        self.enterContext(patch.object(rt.v5, "identity", return_value=(1,)))
        self.check = self.enterContext(patch.object(rt, "_check_app"))
        self.inspect = self.enterContext(patch.object(rt.postgres, "inspect_connection", return_value=self.empty))
        self.ready = self.enterContext(patch.object(rt, "_verify_ready"))
        self.enterContext(patch.object(self.runtime, "status", return_value={"database_ready": True}))

    async def initialize(self):
        return await self.runtime.initialize(self.app, "initialize", self.proof, operator=self.op)

    async def test_operator_only_and_committed_runtime_without_operator_file(self):
        await self.initialize()
        self.assertEqual(self.calls, [V5_MIGRATOR])
        self.conn.run_sync.assert_awaited_once_with(rt.postgres.migrate, initialize_empty=True)
        self.assertEqual(self.check.await_count, 2)
        self.assertTrue(self.check.await_args.kwargs["ready"])
        self.path.unlink()
        self.assertEqual(self.store.load(), (self.app.target, self.app.password))
        self.assertEqual(rt.managed_manager().settings.DATABASE_USER, V5_APP)
        for path in self.store.root.iterdir():
            self.assertNotIn(self.op.password.get_secret_value().encode(), path.read_bytes())
        with self.assertRaises(BootstrapError):
            await rt.upgrade_committed(self.app.database, "20261212_0017")
        self.assertEqual(self.calls, [V5_MIGRATOR])

    async def test_upgrade_uses_operator(self):
        self.store.commit(self.app)
        self.conn.scalar.return_value = False
        self.inspect.return_value = rt.postgres.Inspection("MIGRATION_REQUIRED", revision="20261211_0016")
        await rt.upgrade_committed(self.app.database, "20261211_0016")
        self.assertEqual(self.calls, [V5_MIGRATOR])
        self.conn.run_sync.assert_awaited_once_with(rt.postgres.migrate)

    def test_s72_migration_blocks_main_database(self):
        connection = MagicMock()
        connection.scalar.return_value = self.app.database
        with self.assertRaisesRegex(BootstrapError, "DATABASE_S7_PUBLICATION_GATED"):
            rt.postgres.migrate(connection)

    async def test_reject_mismatch_fallback_and_publication(self):
        for op in (None, self.app, self.op.model_copy(update={"database": "other"}),
                   self.op.model_copy(update={"password": self.app.password})):
            with self.assertRaises(BootstrapError):
                await self.runtime.initialize(self.app, "initialize", self.proof, operator=op)
        self.assertFalse(self.calls)
        with self.assertRaises(BootstrapError):
            self.store.commit(self.op)
        self.assertIsNone(self.store.load())

    async def test_retest_and_failure(self):
        original = self.proof
        self.proof = original + "x"
        with self.assertRaisesRegex(BootstrapError, "RETEST"):
            await self.initialize()
        self.conn.run_sync.assert_not_awaited()
        self.proof = original
        self.ready.side_effect = BootstrapError("DATABASE_SCHEMA_MISMATCH")
        with self.assertRaises(BootstrapError):
            await self.initialize()
        self.assertIsNone(self.store.load())

    async def test_commit_failure_then_reuse(self):
        with patch.object(self.store, "commit", side_effect=OSError):
            with self.assertRaisesRegex(BootstrapError, "BOOTSTRAP_WRITE_FAILED"):
                await self.initialize()
        self.assertIsNone(self.store.load())
        self.conn.run_sync.assert_awaited_once()
        ready = rt.postgres.Inspection("DATABASE_READY", revision="20261212_0017", action="reuse")
        self.inspect.return_value = ready
        proof = self.runtime.operator_proof(self.app, self.op, ready, int(time()) + 60)
        await self.runtime.initialize(self.app, "reuse", proof, operator=self.op)
        self.conn.run_sync.assert_awaited_once()
        self.assertEqual(self.store.load()[0].username, V5_APP)

    def test_privileges(self):
        rights = {(n, p) for mask, names in rt.v5.TABLES.items()
                  for p in mask.split(", ") for n in names.split()}
        rights.update({("chunk_builds", "UPDATE:id"), ("upload_batches", "UPDATE:id"),
                       ("cdp_lexemes(text)", "EXECUTE")})
        self.assertTrue(rt.v5.matches(rights))
        self.assertFalse(rt.v5.matches(rights - {("knowledge_bases", "INSERT")}))
        for extra in (("dynamic_config_keys", "UPDATE"), ("dynamic_config_events", "DELETE"),
                      ("alembic_version", "INSERT"), ("documents", "TRIGGER"), ("documents", "DENIED")):
            self.assertFalse(rt.v5.matches(rights | {extra}))


class Guards(unittest.IsolatedAsyncioTestCase):
    async def test_identity_membership_and_privileged_attributes_fail_closed(self):
        connection = AsyncMock()
        rejected = MagicMock()
        rejected.one_or_none.return_value = None
        connection.execute.return_value = rejected
        with self.assertRaisesRegex(BootstrapError, "TARGET_UNSAFE"):
            await rt.v5.identity(connection, V5_APP)
        query, params = connection.execute.await_args.args
        self.assertEqual(params, {"role": V5_APP, "db": "cdp_v5_dev"})
        for guard in ("pg_auth_members", "member=r.oid", "session_user=current_user",
                      "rolsuper", "rolcreaterole", "rolcreatedb", "rolbypassrls", "rolreplication",
                      "has_database_privilege", "has_schema_privilege", "pg_default_acl"):
            self.assertIn(guard, str(query))

    async def test_busy_ddl_lock_never_yields(self):
        engine = MagicMock()
        engine.dispose = AsyncMock()
        conn = AsyncMock()
        engine.begin.return_value.__aenter__.return_value = conn
        busy = MagicMock()
        busy.scalar_one.return_value = False
        conn.execute.return_value = busy
        with patch.object(rt, "_temporary", return_value=engine):
            with self.assertRaisesRegex(BootstrapError, "INITIALIZING"):
                async with rt._migration_transaction(None):
                    self.fail("lock was not acquired")
        self.assertIn("pg_try_advisory_xact_lock", str(conn.execute.await_args.args[0]))
        engine.dispose.assert_awaited_once()

    async def test_fingerprint_drift_before_grants(self):
        conn = AsyncMock()
        facts, catalog, access, revision, signature = [MagicMock() for _ in range(5)]
        facts.mappings.return_value.one.return_value = dict(
            identity="cdp_v5_dev:1:2:127.0.0.1", version=170011, standby=False,
            default_read_only=False, is_superuser=False, has_schema=True, schema_use=True)
        catalog.scalar_one.return_value = {
            "relations": [["alembic_version", "r"]],
            "columns": [["alembic_version", "version_num", "character varying(32)", True, False]],
        }
        access.scalar_one.return_value = True
        revision.scalars.return_value.all.return_value = ["20261212_0017"]
        signature.scalar_one.return_value = "drift"
        conn.execute.side_effect = [facts, catalog, access, revision, signature]
        with patch.object(rt.v5, "identity"), patch.object(rt.v5, "permissions") as acl:
            result = await rt.postgres.inspect_connection(conn)
        self.assertEqual(result.code, "DATABASE_SCHEMA_MISMATCH")
        acl.assert_not_awaited()
