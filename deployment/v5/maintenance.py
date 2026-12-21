"""Explicit offline maintenance only. No runtime service invokes these commands."""
import asyncio
from getpass import getpass
from hashlib import sha256
import os
from pathlib import Path
from secrets import token_hex
import shutil
import subprocess
import sys

from alembic import command
from alembic.config import Config
import asyncpg
from sqlalchemy import text

from app.db import bootstrap_v5 as acl
from app.db.bootstrap_store import Candidate, V5_APP, V5_DB, V5_MIGRATOR, V5_PRODUCTION
from app.services.configuration_credentials import master_key
from deploy.guard import DATA, STORE, HOST, application, diagnostic, engine, pg, require

OLD, HEAD = "20261220_0044", "20261220_0045"
MIGRATION = Path("/operator/migration.password")
SECRET = Path("/run/secrets/cdp_v5_worker_password")


def write(path, value, uid):
    with path.open("x") as stream:
        stream.write(value)
    path.chmod(0o400)
    os.chown(path, uid, uid)


def tls():
    for name, folder, uid in [("api", "/tls", 10001), ("ui", "/ui", 1000)]:
        base = Path(folder) / name
        key, cert = base.with_suffix(".key"), base.with_suffix(".crt")
        require(not key.exists() and not cert.exists(), "TLS_ALREADY_EXISTS")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:3072", "-nodes",
                        "-days", "365", "-subj", f"/CN={name}", "-addext",
                        f"subjectAltName=DNS:{name},DNS:localhost,IP:127.0.0.1",
                        "-keyout", key, "-out", cert], check=True, stderr=subprocess.DEVNULL)
        os.chown(key, uid, uid)
        cert.chmod(0o444)
    shutil.copy("/tls/api.crt", "/ui/api.crt")
    Path("/ui/api.crt").chmod(0o444)


def candidate(role, value):
    return Candidate(host=HOST, database=V5_DB, username=role, ssl_mode="disable", password=value)


async def initialize():
    require(not any(DATA.iterdir()) and not SECRET.exists() and not MIGRATION.exists(), "FRESH_ONLY")
    app, migrator, worker = (token_hex(32) for _ in range(3))
    host = await pg.pinned_host(candidate(V5_APP, app))
    password = (Path("/run/secrets-admin/bootstrap_password").read_text(encoding="utf8").rstrip("\n")
                if V5_PRODUCTION else os.environ["V5_PG_PASSWORD"])
    admin = await asyncpg.connect(host=host, user="cdp_v5_bootstrap", database=V5_DB,
                                  password=password, timeout=5)
    try:
        async with admin.transaction():
            require(await admin.fetchval("""SELECT current_user='cdp_v5_bootstrap'
                AND current_database()=$1 AND current_setting('server_version_num')::int/10000=17
                AND NOT EXISTS(SELECT FROM pg_class WHERE relnamespace='public'::regnamespace)""", V5_DB),
                    "FRESH_PG17_REQUIRED")
            await admin.execute(f"""
                REVOKE ALL ON DATABASE {V5_DB} FROM PUBLIC;
                REVOKE ALL ON SCHEMA public FROM PUBLIC;
                CREATE ROLE cdp_v5_app LOGIN NOINHERIT;
                CREATE ROLE cdp_v5_migrator LOGIN NOINHERIT;
                GRANT CONNECT ON DATABASE {V5_DB} TO cdp_v5_app,cdp_v5_migrator;
                GRANT USAGE ON SCHEMA public TO cdp_v5_app,cdp_v5_migrator;
                GRANT CREATE ON SCHEMA public TO cdp_v5_migrator;
                ALTER DEFAULT PRIVILEGES FOR ROLE cdp_v5_migrator REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
            """)
            sql = Path("/app/deploy/init_v5_worker.sql").read_text()
            await admin.execute(sql.split("BEGIN;", 1)[1].split("COMMIT;", 1)[0])
            for role, value in [(V5_APP, app), (V5_MIGRATOR, migrator), ("cdp_v5_worker", worker)]:
                await admin.execute(f"ALTER ROLE {role} PASSWORD '{value}'")
            tls()
            write(MIGRATION, migrator, 0)
            write(SECRET, worker, 10001)
            os.chown(DATA, 10001, 10001)
            with STORE.lock():
                STORE.commit(candidate(V5_APP, app))
    finally:
        await admin.close()


async def migrate(fresh, revision):
    require(pg.schema_contract()[0] == HEAD, "UNREVIEWED_HEAD")
    app = application()
    target, password = STORE.load()
    secret = MIGRATION.read_text().strip()
    worker = STORE.worker_candidate()
    require(len({secret, password.get_secret_value(), worker.password.get_secret_value()}) == 3,
            "SEPARATE_PASSWORDS_REQUIRED")
    session = await pg.connect(worker, worker.password)
    await session.close()
    login = Candidate(**target.model_dump(exclude={"username"}), username=V5_MIGRATOR, password=secret)
    db = engine(login, login.password)
    async with db.begin() as conn:
        require(await conn.scalar(text(f"SELECT pg_try_advisory_xact_lock({pg.DDL_LOCK})")), "BUSY")
        await conn.execute(text("SET LOCAL lock_timeout='5s'"))
        await acl.identity(conn, V5_MIGRATOR)
        require(await conn.scalar(text("SELECT current_setting('server_version_num')::int/10000=17")),
                "PG17_REQUIRED")
        if fresh:
            require((await pg.inspect_connection(conn, migration=True)).state == "DATABASE_EMPTY", "NOT_EMPTY")
        else:
            signature = await conn.scalar(text(f"SELECT ({pg.SCHEMA_SQL})::text"))
            require(await conn.scalar(text("SELECT version_num FROM alembic_version")) == OLD and
                    sha256(signature.encode()).hexdigest() == pg.schema_contract()[1][OLD], "EXPECTED_0044")
            require(await acl.permissions(conn, chunk_foundation=True, index_versions=True, user_admin=True,
                        knowledge_completion=True, document_management=True, confidential_view=True,
                        task_center=True, document_retrieval=True), "ACL_DRIFT")
            async with app.connect() as check:
                require(await master_key(check, STORE), "MASTER_KEY_REQUIRED")
        cfg = Config("/app/alembic.ini")
        cfg.attributes["initialize_empty_bootstrap"] = fresh
        def upgrade(sync):
            cfg.attributes["connection"] = sync
            command.upgrade(cfg, revision)
        await conn.run_sync(upgrade)
        if fresh:
            await acl.grant_initial(conn)
            await conn.execute(text("""INSERT INTO principals(principal_id,issuer,subject,kind,status)
                SELECT id,'internal','mineru-' || replace(id::text,'-',''),'service','active'
                FROM (SELECT gen_random_uuid() AS id) p"""))
        if revision == HEAD:
            status = await pg.inspect_connection(conn, migration=True)
            require(status.state == "DATABASE_READY", status.code or status.state)
    if fresh:
        async with app.begin() as conn:
            await master_key(conn, STORE, initialize=True)
        for file in [STORE.root, *STORE.root.iterdir()]:
            os.chown(file, 10001, 10001)
    await app.dispose()
    await db.dispose()
    print("Maintenance complete", revision)


async def main(action):
    os.umask(0o077)
    if action == "tls":
        tls()
    elif action == "stage":
        require(sys.stdin.isatty() and not SECRET.exists() and not MIGRATION.exists(), "TTY_AND_EMPTY_VOLUMES_REQUIRED")
        target, password = STORE.load()
        target.require_role(V5_APP)
        require(target.host == HOST, "DATABASE_TARGET_UNSAFE")
        values = {}
        for role in (V5_MIGRATOR, "cdp_v5_worker"):
            value = getpass(role + " password: ")
            require(value.isascii() and value.strip() == value and value and
                    value != password.get_secret_value() and value not in values.values(), "INVALID_SECRET")
            login = Candidate(**target.model_dump(exclude={"username"}), username=role, password=value)
            session = await pg.connect(login, login.password)
            await session.close()
            values[role] = value
        write(MIGRATION, values[V5_MIGRATOR], 0)
        write(SECRET, values["cdp_v5_worker"], 10001)
    elif action in ("init", "fixture40", "fixture41", "fixture42", "fixture43", "fixture44"):
        require(action == "init" or (not V5_PRODUCTION and os.environ["PROJECT"].startswith("cdp-m33-")), "TEST_ONLY")
        await initialize()
        await migrate(True, {"fixture40": "20261218_0040", "fixture41": "20261218_0041", "fixture42": "20261219_0042", "fixture43": "20261219_0043", "fixture44": OLD}.get(action, HEAD))
    elif action == "upgrade":
        require(os.getenv("V5_RELEASE") == "approved-0044-to-0045", "RELEASE_APPROVAL_REQUIRED")
        await migrate(False, HEAD)
    else:
        raise SystemExit("Expected init, stage, tls or upgrade")


if __name__ == "__main__":
    try:
        asyncio.run(asyncio.wait_for(main(sys.argv[1]), 180))
    except Exception as exc:
        import traceback
        print(diagnostic(exc), [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)][-8:])
        sys.exit(1)
