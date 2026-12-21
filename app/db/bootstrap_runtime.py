"""Bootstrap readiness and first-run transaction coordinator."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from hashlib import sha256
import hmac
from time import monotonic, time

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.db.bootstrap_store import BootstrapError, BootstrapStore, Candidate
from app.db import bootstrap_postgres as postgres
from app.db import bootstrap_v5 as v5
from app.schemas.dynamic_configuration import ConfigurationError
from app.services.configuration_credentials import master_key


def bootstrap_store() -> BootstrapStore:
    from app.core.config import get_config_bundle

    return BootstrapStore(get_config_bundle().settings.DATA_DIR)


def current_bundle():
    """Add the committed database fields to the runtime digest without mutating YAML."""
    from app.core.config import get_config_bundle
    from app.core.config_loader import SecretStatus

    bundle = get_config_bundle()
    try:
        pair = BootstrapStore(bundle.settings.DATA_DIR).load()
    except BootstrapError:
        return bundle  # Runtime readiness remains blocked; never create a legacy pool here.
    if pair is None:
        return bundle
    target, password = pair
    sources = dict(bundle.field_sources)
    for key in ("host", "port", "name", "user", "ssl_mode"):
        sources[f"infrastructure.database.{key}"] = "bootstrap"
    secrets = {**bundle.secret_statuses, "infrastructure.database.password":
               SecretStatus("infrastructure.database.password", True, "file", "bootstrap/postgres.password")}
    return replace(bundle, database_settings=target.database_settings(password), field_sources=sources,
                   secret_statuses=secrets, sources=(*bundle.sources, "bootstrap/database.json"))


def managed_manager():
    from app.db.session import DatabaseManager

    pair = bootstrap_store().load()
    if pair is None:
        raise BootstrapError("SETUP_REQUIRED")
    target, password = pair
    return DatabaseManager(target.database_settings(password), async_creator=lambda: postgres.connect(target, password))


def _temporary(candidate: Candidate, *, command_timeout: int = 90):
    target = candidate.target
    return create_async_engine(
        "postgresql+asyncpg://",
        poolclass=NullPool,
        hide_parameters=True,
        async_creator=lambda: postgres.connect(target, candidate.password, command_timeout=command_timeout),
    )


async def check_candidate(candidate: Candidate, *, migration=False) -> postgres.Inspection:
    if candidate.v5:
        candidate.require_role(v5.V5_MIGRATOR if migration else v5.V5_APP)
    engine = _temporary(candidate, command_timeout=6)
    try:
        return await postgres.inspect_read_only(engine, migration=migration)
    finally:
        await engine.dispose()


@asynccontextmanager
async def _migration_transaction(candidate: Candidate):
    engine = _temporary(candidate)
    try:
        async with asyncio.timeout(110), engine.begin() as conn:
            await conn.execute(text("SET LOCAL lock_timeout = '4s'"))
            await conn.execute(text("SET LOCAL statement_timeout = '30s'"))
            if not (await conn.execute(text("SELECT pg_try_advisory_xact_lock(:key)"),
                                       {"key": postgres.DDL_LOCK})).scalar_one():
                raise BootstrapError("INITIALIZING")
            yield conn
    except ConfigurationError as exc:
        raise BootstrapError(str(exc)) from None
    except BootstrapError:
        raise
    except Exception:
        raise BootstrapError("DATABASE_INITIALIZATION_FAILED") from None
    finally:
        await engine.dispose()


async def _verify_ready(conn, store, *, migration=False):
    if (await postgres.inspect_connection(conn, migration=migration)).state != "DATABASE_READY":
        raise BootstrapError("DATABASE_INITIALIZATION_FAILED")
    await master_key(conn, store)


def _validate_pair(app, operator):
    app.require_role(v5.V5_APP)
    if operator is None:
        raise BootstrapError("DATABASE_MIGRATION_CREDENTIAL_REQUIRED")
    operator.require_role(v5.V5_MIGRATOR)
    if operator.ssl_mode != app.ssl_mode or operator.password == app.password:
        raise BootstrapError("DATABASE_TARGET_UNSAFE")


async def _check_app(app, server, store, *, ready=False):
    engine = _temporary(app)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SET TRANSACTION READ ONLY"))
            if await v5.identity(conn, v5.V5_APP) != server:
                raise BootstrapError("DATABASE_TARGET_UNSAFE")
            if ready:
                await _verify_ready(conn, store)
    except BootstrapError:
        raise
    except Exception:
        raise BootstrapError("DATABASE_APPLICATION_CHECK_FAILED") from None
    finally:
        await engine.dispose()


async def upgrade_committed(database: str, expected_revision: str) -> str:
    """Operator-only, explicitly targeted upgrade of an already committed deployment."""
    store = bootstrap_store()
    if not store.managed or store.load() is None:
        raise BootstrapError("SETUP_REQUIRED")
    with store.lock():
        pair = store.load()
        if pair is None:
            raise BootstrapError("SETUP_REQUIRED")
        target, password = pair
        head, revisions = postgres.schema_contract()
        if target.database != database or expected_revision not in revisions:
            raise BootstrapError("DATABASE_UPGRADE_TARGET_MISMATCH")
        candidate = Candidate(**target.model_dump(), password=password)
        operator = store.migration_candidate(candidate) if candidate.v5 else candidate
        if candidate.v5:
            _validate_pair(candidate, operator)
        async with _migration_transaction(operator) as conn:
            if candidate.v5:
                server = await v5.identity(conn, v5.V5_MIGRATOR)
                await _check_app(candidate, server, store)
            current = await postgres.inspect_connection(conn, migration=candidate.v5)
            if current.state != "DATABASE_READY":
                if current.state != "MIGRATION_REQUIRED" or current.revision != expected_revision:
                    raise BootstrapError("DATABASE_UPGRADE_REVISION_MISMATCH")
                if candidate.v5 and await conn.scalar(text("""
                    SELECT EXISTS(SELECT FROM pg_stat_activity WHERE datname=current_database()
                        AND pid<>pg_backend_pid() AND backend_type='client backend')
                    OR EXISTS(SELECT FROM v5_runs WHERE run_state IN ('planned','queued','running'))
                """)):
                    raise BootstrapError("DATABASE_TARGET_UNSAFE")
                await conn.run_sync(postgres.migrate)
            await _verify_ready(conn, store, migration=candidate.v5)
        if candidate.v5:
            await _check_app(candidate, server, store, ready=True)
        return head


class Runtime:
    def __init__(self):
        self.cached = None
        self.checked_at = float("-inf")
        self.lock = asyncio.Lock()

    @property
    def signing_key(self):
        return bootstrap_store().proof_key()

    def proof(self, candidate: Candidate, inspection: postgres.Inspection, expires: int) -> str:
        content = candidate.confirmation(inspection.action or "", inspection.revision, inspection.identity)
        return f"{expires}.{hmac.new(self.signing_key, f'{expires}.{content}'.encode(), sha256).hexdigest()}"

    def new_proof(self, candidate: Candidate, inspection: postgres.Inspection) -> str | None:
        return self.proof(candidate, inspection, int(time()) + 300) if inspection.action else None

    async def status(self, *, force: bool = False, observe_setup: bool = True) -> dict:
        store = bootstrap_store()
        if not store.managed:
            return {"state": "DATABASE_READY", "source": "deployment", "configured": True,
                    "database_ready": None, "business_ready": True, "worker_state": "deployment"}
        configured = False
        try:
            if observe_setup and store.initializing():
                inspection = postgres.Inspection("INITIALIZING")
            elif (pair := store.load()) is None:
                inspection = postgres.Inspection("SETUP_REQUIRED")
            else:
                configured = True
                async with self.lock:
                    if force or self.cached is None or monotonic() - self.checked_at >= 2:
                        from app.db.session import get_database_manager

                        db = get_database_manager()
                        target, password = pair
                        previous = self.cached
                        if db.settings == target.database_settings(password):
                            self.cached = await check_candidate(Candidate(**target.model_dump(), password=password))
                            if previous is not None and previous.state != "DATABASE_READY" and self.cached.state == "DATABASE_READY":
                                await db.engine.dispose()
                        else:
                            self.cached = postgres.Inspection("DATABASE_INCOMPATIBLE", "BOOTSTRAP_REPLACED")
                        self.checked_at = monotonic()
                    inspection = self.cached
        except (BootstrapError, OSError):
            inspection = postgres.Inspection("DATABASE_INCOMPATIBLE", "BOOTSTRAP_INVALID")
            configured = True   # Invalid committed state must remain locked.
        ready = configured and inspection.state == "DATABASE_READY"
        return {**inspection.public(), "source": "bootstrap", "configured": configured, "database_ready": ready,
                "business_ready": None if ready else False, "worker_state": "per_task" if ready else "waiting_database"}

    def operator_proof(self, app, operator, inspection, expires):
        _validate_pair(app, operator)
        bound = self.proof(operator, inspection, expires) + self.proof(app, inspection, expires)
        return f"{expires}.{hmac.new(self.signing_key, bound.encode(), sha256).hexdigest()}"

    async def initialize(self, candidate: Candidate, action: str, proof: str, *,
                         operator: Candidate | None = None) -> dict:
        if candidate.v5 or operator is not None:
            _validate_pair(candidate, operator)
        store = bootstrap_store()
        try:
            with store.lock():
                if not store.managed or store.load() is not None:
                    raise BootstrapError("SETUP_LOCKED")
                async with _migration_transaction(operator or candidate) as conn:
                    if candidate.v5:
                        server = await v5.identity(conn, v5.V5_MIGRATOR)
                        await _check_app(candidate, server, store)
                    inspection = await postgres.inspect_connection(conn, migration=candidate.v5)
                    expires = int(proof.split(".", 1)[0])
                    expected = (self.operator_proof(candidate, operator, inspection, expires)
                                if candidate.v5 else self.proof(candidate, inspection, expires))
                    if (inspection.action != action or expires < time()
                            or not hmac.compare_digest(proof, expected)):
                        raise BootstrapError("DATABASE_RETEST_REQUIRED")
                    if action != "reuse":
                        await conn.run_sync(postgres.migrate, initialize_empty=action == "initialize")
                        if candidate.v5 and action == "initialize":
                            await v5.grant_initial(conn)
                    await _verify_ready(conn, store, migration=candidate.v5)
                # The transaction commits before publishing the local pointer. If this write fails,
                # a new test sees the ready schema and offers reuse with no further DDL.
                if candidate.v5:
                    await _check_app(candidate, server, store, ready=True)
                store.commit(candidate)
                if candidate.v5 and store.load() != (candidate.target, candidate.password):
                    raise BootstrapError("BOOTSTRAP_WRITE_FAILED")
        except OSError:
            raise BootstrapError("BOOTSTRAP_WRITE_FAILED") from None
        return {**await self.status(force=True), "business_ready": False}

    async def close(self):
        from app.db.session import get_database_manager

        if get_database_manager.cache_info().currsize:
            await get_database_manager().dispose()
            get_database_manager.cache_clear()
        self.cached = None
