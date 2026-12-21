"""Build a disposable 17 cluster fixture only on the isolated test network."""
import asyncio
import hashlib
import os
import re

import asyncpg
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from app.db import bootstrap_postgres as pg, bootstrap_v5 as acl


async def prepare(*, use_upgrade=False):
    host = os.environ["CDP_S81_TEST"]
    assert host == "cdp-s81a-pg"
    admin = await asyncpg.connect(host=host, user="postgres", database="postgres", ssl=False)
    assert admin.get_server_version().major == 17
    if not await admin.fetchval("select exists(select from pg_roles where rolname='cdp_v5_bootstrap')"):
        await admin.execute("CREATE ROLE cdp_v5_bootstrap LOGIN")
    if not await admin.fetchval("select exists(select from pg_roles where rolname='cdp_v5_app')"):
        await admin.execute("""
            CREATE ROLE cdp_v5_app LOGIN;
            CREATE ROLE cdp_v5_migrator LOGIN;
            CREATE ROLE cdp_v5_worker LOGIN NOINHERIT;
        """)
    databases = {}
    for path in ("upgrade", "empty"):
        db = "s81_" + path + "_" + os.urandom(4).hex()
        databases[path] = db
        await admin.execute(f"CREATE DATABASE {db} OWNER cdp_v5_bootstrap")
        root = await asyncpg.connect(host=host, user="postgres", database=db, ssl=False)
        await root.execute(f"""
            REVOKE ALL ON DATABASE {db} FROM PUBLIC;
            GRANT CONNECT ON DATABASE {db} TO cdp_v5_app,cdp_v5_migrator,cdp_v5_worker;
            REVOKE ALL ON SCHEMA public FROM PUBLIC;
            GRANT USAGE ON SCHEMA public TO cdp_v5_app,cdp_v5_migrator,cdp_v5_worker;
            GRANT CREATE ON SCHEMA public TO cdp_v5_migrator;
            ALTER DEFAULT PRIVILEGES FOR ROLE cdp_v5_migrator REVOKE EXECUTE ON FUNCTIONS FROM PUBLIC;
        """)
        await root.close()
        engine = create_async_engine(f"postgresql+asyncpg://cdp_v5_migrator@{host}/{db}")
        for idx, rev in enumerate((["20261219_0042", "20261219_0043", "20261220_0044"] if path == "upgrade" else []) + ["20261220_0045"]):
            async with engine.begin() as conn:
                def migrate(sync):
                    cfg = Config("alembic.ini")
                    cfg.attributes.update(connection=sync, initialize_empty_bootstrap=idx == 0)
                    command.upgrade(cfg, rev)
                await conn.run_sync(migrate)
                if idx == 0:
                    await acl.grant_initial(conn)
                signature = await conn.scalar(text(f"SELECT ({pg.SCHEMA_SQL})::text"))
                digest = hashlib.sha256(signature.encode()).hexdigest()
                dev = re.sub(r"\bcdp_v5_(worker|app|migrator)\b", r"cdp_dev_\1", signature)
                print(db, rev, digest, hashlib.sha256(dev.encode()).hexdigest(), flush=True)
                assert digest == pg.schema_contract()[1][rev]
                from deployment.release import dev_image
                expected = {"20261219_0042": dev_image.LEXICAL_DEV_SCHEMA,
                            "20261219_0043": dev_image.PREVIOUS_DEV_SCHEMA,
                            "20261220_0044": dev_image.AGENT_DEV_SCHEMA,
                            "20261220_0045": dev_image.DEV_SCHEMA}[rev]
                assert hashlib.sha256(dev.encode()).hexdigest().encode() == expected
                assert await acl.permissions(conn, chunk_foundation=True, index_versions=True, user_admin=True,
                                             knowledge_completion=True, document_management=True,
                                             confidential_view=True, task_center=True, document_retrieval=True)
        await engine.dispose()
    await admin.close()
    return databases["upgrade" if use_upgrade else "empty"]


if __name__ == "__main__":
    asyncio.run(prepare())
