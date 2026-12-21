"""Local operator-only forward checks. Never publish or replace Bootstrap state."""
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.db import bootstrap_runtime as runtime, bootstrap_v5 as v5
from app.db.bootstrap_store import BootstrapError, BootstrapStore, Candidate

pg = runtime.postgres
BASE = "20261211_0016"
ARCHIVE = "20261212_0017"
IDENTITY = "20261213_0018"
ASSETS = "20261213_0019"
KNOWLEDGE = "20261213_0020"
AUTHORIZATION = "20261213_0021"
PROCESSING = "20261214_0022"
VERSIONS = "20261214_0023"
CHUNK_FOUNDATION = "20261214_0024"
INDEX_VERSIONS = "20261215_0025"
USER_ADMIN = "20261215_0026"
KNOWLEDGE_COMPLETION = "20261215_0027"
DOCUMENT_MANAGEMENT = "20261215_0028"
CONFIDENTIAL_VIEW = "20261215_0029"
DOCUMENT_DELETION_COMPLETION = "20261215_0030"
DOCUMENT_UPDATE_WORKER = "20261215_0031"
RUN_CONTENT_SNAPSHOT = "20261215_0032"
PURGE_POINTER_CLEANUP = "20261215_0033"
DOCUMENT_UPLOAD_FOUNDATION = "20261216_0034"
TASK_CENTER = "20261217_0035"
VLM_CAPTION_STAGE = "20261217_0036"
DOCUMENT_RETRIEVAL = "20261217_0037"
STEPS = {None: BASE, BASE: ARCHIVE, ARCHIVE: IDENTITY, IDENTITY: ASSETS, ASSETS: KNOWLEDGE,
         KNOWLEDGE: AUTHORIZATION, AUTHORIZATION: PROCESSING, PROCESSING: VERSIONS,
         VERSIONS: CHUNK_FOUNDATION, CHUNK_FOUNDATION: INDEX_VERSIONS,
         INDEX_VERSIONS: USER_ADMIN, USER_ADMIN: KNOWLEDGE_COMPLETION,
         KNOWLEDGE_COMPLETION: DOCUMENT_MANAGEMENT, DOCUMENT_MANAGEMENT: CONFIDENTIAL_VIEW,
         CONFIDENTIAL_VIEW: DOCUMENT_DELETION_COMPLETION,
         DOCUMENT_DELETION_COMPLETION: DOCUMENT_UPDATE_WORKER,
         DOCUMENT_UPDATE_WORKER: RUN_CONTENT_SNAPSHOT,
         RUN_CONTENT_SNAPSHOT: PURGE_POINTER_CLEANUP,
         PURGE_POINTER_CLEANUP: DOCUMENT_UPLOAD_FOUNDATION,
         DOCUMENT_UPLOAD_FOUNDATION: TASK_CENTER,
         TASK_CENTER: VLM_CAPTION_STAGE,
         VLM_CAPTION_STAGE: DOCUMENT_RETRIEVAL, DOCUMENT_RETRIEVAL: "20261218_0038",
         "20261218_0038": "20261218_0039", "20261218_0039": "20261218_0040",
         "20261218_0040": "20261218_0041", "20261218_0041": "20261219_0042",
         "20261219_0042": "20261219_0043", "20261219_0043": "20261220_0044",
         "20261220_0044": "20261220_0045"}


def candidates(store):
    target, password = store.load()
    app = Candidate(**target.model_dump(), password=password)
    operator = store.migration_candidate(app)
    runtime._validate_pair(app, operator)
    return tuple(c.model_copy(update={"database": v5.VALIDATION_DB}) for c in (app, operator))


def _historical(connection, revision):
    cfg = Config(str(pg.ROOT / "alembic.ini"))
    cfg.attributes.update(connection=connection, initialize_empty_bootstrap=revision == BASE)
    command.upgrade(cfg, revision)


async def _verify(conn, revision, store, *, migration):
    state = await pg.inspect_connection(conn, migration=migration, validation=True)
    head = pg.schema_contract()[0]
    expected = "DATABASE_READY" if revision == head else "MIGRATION_REQUIRED"
    if (state.revision != revision or state.state != expected
            or not await v5.permissions(conn, before_archive=revision == BASE,
                                        identity_tables=revision >= IDENTITY,
                                        asset_tables=revision >= ASSETS,
                                        knowledge_tables=revision >= KNOWLEDGE,
                                        authorization=revision >= AUTHORIZATION,
                                        processing=revision >= PROCESSING,
                                        versions=revision >= VERSIONS,
                                        chunk_foundation=revision >= CHUNK_FOUNDATION,
                                        index_versions=revision >= INDEX_VERSIONS,
                                        user_admin=revision >= USER_ADMIN,
                                        knowledge_completion=revision >= KNOWLEDGE_COMPLETION,
                                        document_management=revision >= DOCUMENT_MANAGEMENT,
                                        confidential_view=revision >= CONFIDENTIAL_VIEW,
                                        task_center=revision >= TASK_CENTER,
                                        document_retrieval=revision >= DOCUMENT_RETRIEVAL)):
        raise BootstrapError(state.code or "DATABASE_UPGRADE_REVISION_MISMATCH")
    await runtime.master_key(conn, store)


async def _application(app, server, store, revision=None):
    engine = runtime._temporary(app)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            if await v5.identity(conn, v5.V5_APP, validation=True) != server:
                raise BootstrapError("DATABASE_TARGET_UNSAFE")
            if revision:
                await _verify(conn, revision, store, migration=False)
    finally:
        await engine.dispose()


async def upgrade(expected, target):
    head, fingerprints = pg.schema_contract()
    if target not in fingerprints or STEPS.get(expected) != target:
        raise BootstrapError("DATABASE_UPGRADE_TARGET_MISMATCH")
    source = runtime.bootstrap_store()
    isolated = BootstrapStore(source.root.parent / "s6-validation")
    with source.lock():
        app, operator = candidates(source)
        async with runtime._migration_transaction(operator) as conn:
            await conn.execute(text("SET LOCAL statement_timeout='20s'"))
            server = await v5.identity(conn, v5.V5_MIGRATOR, validation=True)
            await _application(app, server, isolated)
            if await conn.scalar(text("""
                SELECT count(*) FROM pg_stat_activity WHERE datname=current_database()
                AND pid<>pg_backend_pid() AND backend_type='client backend'
            """)):
                raise BootstrapError("DATABASE_TARGET_UNSAFE")
            if expected is None:
                state = await pg.inspect_connection(conn, migration=True, validation=True)
                if state.state != "DATABASE_EMPTY":
                    raise BootstrapError("DATABASE_NOT_EMPTY")
            else:
                await _verify(conn, expected, isolated, migration=True)
            if target == head:
                await conn.run_sync(pg.migrate, initialize_empty=expected is None)
            else:
                await conn.run_sync(_historical, target)
            if target == BASE:
                await v5.grant_initial(conn, before_archive=True)
            elif target == ARCHIVE:
                await conn.execute(text("GRANT SELECT, INSERT ON public.model_registry_archive TO cdp_v5_app"))
            await _verify(conn, target, isolated, migration=True)
        # A historical revision below head is intentionally not application-ready.
        await _application(app, server, isolated, target if target == head else None)
        return server[0], target
