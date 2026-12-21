"""Opt-in S1 acceptance against fresh, dedicated s1_* databases on the lab host pg."""

import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.db import bootstrap_postgres as postgres
from app.db import bootstrap_runtime as bootstrap
from app.db.bootstrap_store import BootstrapError, BootstrapStore, Candidate, _replace


def candidate(database, **changes):
    return Candidate(**({"host": "pg", "port": 5432, "database": database, "username": "s1_app",
                        "password": os.environ["CDP_S1_LAB_DATABASE_PASSWORD"], "ssl_mode": "disable"} | changes))


async def query(target, statement, *, revision=None):
    engine = bootstrap._temporary(target)
    try:
        async with engine.begin() as connection:
            if revision:
                def upgrade(sync_connection):
                    command.upgrade(configured_alembic(sync_connection), revision)

                await connection.run_sync(upgrade)
            result = await connection.execute(text(statement))
            return result.scalar() if result.returns_rows else None
    finally:
        await engine.dispose()


async def expect_check(target, state, code=None):
    report = await bootstrap.check_candidate(target)
    assert (report.state, report.code) == (state, code), report.public()
    return report


async def expect_failure(awaitable, code):
    try:
        await awaitable
    except BootstrapError as exc:
        assert str(exc) == code, str(exc)
    else:
        raise AssertionError(f"Expected {code}")


async def configure(runtime, target, inspection):
    return await runtime.initialize(target, inspection.action, runtime.new_proof(target, inspection))


async def check_fixtures():
    head = postgres.schema_contract()[0]
    current = candidate("s1_current")
    await expect_check(candidate("s1_current", password="s1-wrong"), "DATABASE_UNREACHABLE", "DATABASE_AUTH_FAILED")
    await expect_check(candidate("s1_current", username="s1_missing_role"), "DATABASE_UNREACHABLE", "DATABASE_AUTH_FAILED")
    await expect_check(candidate("s1_current", host="unapproved"), "DATABASE_UNREACHABLE", "DATABASE_TARGET_DENIED")
    await expect_check(candidate("s1_current", host="missing"), "DATABASE_UNREACHABLE", "DATABASE_CONNECTION_FAILED")
    await expect_check(candidate("s1_current", port=5433), "DATABASE_UNREACHABLE", "DATABASE_CONNECTION_FAILED")
    await expect_check(candidate("s1_no_database"), "DATABASE_UNREACHABLE", "DATABASE_NOT_FOUND")
    await expect_check(candidate("s1_current", ssl_mode="verify-full"), "DATABASE_UNREACHABLE", "DATABASE_TLS_FAILED")
    print("PASS auth, DNS, port, denylist, missing DB, and failed TLS", flush=True)

    relation = "SELECT to_regclass('public.alembic_version')"
    count = "SELECT count(*) FROM knowledge_bases WHERE name='S1 retained fixture'"
    seed = "INSERT INTO knowledge_bases (id,name) VALUES ('4606035a-7d1d-481c-b974-aecdec036ad1','S1 retained fixture')"
    assert await query(current, relation) is None
    assert (await expect_check(current, "DATABASE_EMPTY")).action == "initialize"
    assert await query(current, relation) is None
    print("PASS read-only Test Connection did not create tables or stamp Alembic", flush=True)
    await query(current, seed, revision=head)
    ready = await expect_check(current, "DATABASE_READY")
    assert ready.action == "reuse" and ready.revision == head
    async with isolated_runtime() as (runtime, store):
        assert (await configure(runtime, current, ready))["database_ready"]
        assert await query(current, count) == 1
        assert S_IMODE(store.root.stat().st_mode) == 0o700
        assert {p.name: S_IMODE(p.stat().st_mode) for p in store.root.iterdir()} == {
            ".confirmation.lock": 0o600, "confirmation.key": 0o600,
            ".setup.lock": 0o600, "database.json": 0o600, "postgres.password": 0o600,
        }
        assert current.password.get_secret_value() not in (store.root / "database.json").read_text()
        assert (await bootstrap.Runtime().status(force=True))["database_ready"]
        (store.root / "postgres.password").chmod(0o644)
        assert (await runtime.status(force=True))["code"] == "BOOTSTRAP_INVALID"
    print("PASS reuse retained existing data, POSIX permissions, lock, restart read, and fail closed", flush=True)

    old = candidate("s1_old")
    await query(old, seed, revision="20261130_0012")
    upgrade = await expect_check(old, "MIGRATION_REQUIRED")
    assert upgrade.action == "migrate" and upgrade.revision == "20261130_0012"
    async with isolated_runtime() as (runtime, _):
        result = await configure(runtime, old, upgrade)
        assert result["revision"] == head and await query(old, count) == 1
    print(f"PASS confirmed migration 0012 -> {head} retained existing data", flush=True)

    for name, statement, revision, code in [
        ("s1_unknown", "CREATE TABLE another_application (id bigint)", None, "DATABASE_UNKNOWN_SCHEMA"),
        ("s1_partial", "ALTER TABLE knowledge_bases DROP COLUMN description", head, "DATABASE_SCHEMA_MISMATCH"),
        ("s1_future", "UPDATE alembic_version SET version_num='20991231_9999'", head, "DATABASE_NEWER_REVISION"),
    ]:
        target = candidate(name)
        await query(target, statement, revision=revision)
        assert (await expect_check(target, "DATABASE_INCOMPATIBLE", code)).action is None
    print("PASS unknown, partial and newer schema refused", flush=True)


@asynccontextmanager
async def isolated_runtime():
    with TemporaryDirectory(prefix="s1-runtime-") as directory:
        store = BootstrapStore(Path(directory))
        runtime = bootstrap.Runtime()
        with patch.object(bootstrap, "bootstrap_store", return_value=store):
            try:
                yield runtime, store
            finally:
                await runtime.close()


async def check_recovery():
    target = candidate("s1_interrupt")
    async with isolated_runtime() as (runtime, store):
        empty = await expect_check(target, "DATABASE_EMPTY")

        def interrupted(connection):
            postgres.command.upgrade(configured_alembic(connection), "20261130_0012")
            raise RuntimeError("synthetic migration interruption")

        with patch.object(postgres, "migrate", side_effect=interrupted):
            await expect_failure(configure(runtime, target, empty), "DATABASE_INITIALIZATION_FAILED")
        assert store.load() is None
        await expect_check(target, "DATABASE_EMPTY")  # Transaction rolled back actual migration writes.

        def fail_publish(path, data):
            if path.name == "database.json":
                raise OSError("synthetic failure publishing pointer")
            _replace(path, data)

        with patch("app.db.bootstrap_store._replace", side_effect=fail_publish):
            await expect_failure(configure(runtime, target, empty), "BOOTSTRAP_WRITE_FAILED")
        assert store.load() is None and (store.root / "postgres.password").is_file()
        ready = await expect_check(target, "DATABASE_READY")
        assert ready.action == "reuse"
        with patch.object(postgres, "migrate", side_effect=AssertionError("reuse must skip migration")):
            assert (await configure(runtime, target, ready))["database_ready"]
        assert not list(store.root.glob(".stage-*"))
    print("PASS real transaction rollback, pointer publication interruption, and reuse retry", flush=True)

    target = candidate("s1_race")
    async with isolated_runtime() as (runtime, store):
        empty = await expect_check(target, "DATABASE_EMPTY")
        # Independent connection holds the PostgreSQL lock as a separate installer would.
        blocker = bootstrap._temporary(target)
        try:
            async with blocker.begin() as conn:
                await conn.execute(text("SELECT pg_advisory_xact_lock(:lock)"), {"lock": postgres.DDL_LOCK})
                await expect_failure(configure(runtime, target, empty), "INITIALIZING")
        finally:
            await blocker.dispose()
        first = asyncio.create_task(configure(runtime, target, empty))
        while not store.initializing():
            assert not first.done()
            await asyncio.sleep(0)
        await expect_failure(configure(runtime, target, empty), "INITIALIZING")
        assert (await first)["database_ready"]
        await expect_failure(configure(runtime, target, empty), "SETUP_LOCKED")
    print("PASS local and PostgreSQL mutexes, committed setup cannot run again", flush=True)


def configured_alembic(connection):
    cfg = Config(str(postgres.ROOT / "alembic.ini"))
    cfg.attributes["connection"] = connection
    return cfg


async def main():
    assert os.environ.get("CDP_S1_SCENARIO") == "isolated-postgres-only"
    assert os.environ.get("CDP_SETUP_DATABASE_NETWORKS") == "172.30.94.0/24"
    await check_fixtures()
    await check_recovery()


if __name__ == "__main__":
    asyncio.run(main())
