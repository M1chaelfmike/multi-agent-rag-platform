"""Accept locally known descendants only while the P3 lease contract survives."""
from pathlib import Path

from sqlalchemy import text

from app.services.kb_embedding import AGENT_REVISIONS, GLOBAL_DEFAULTS_REVISIONS, REGISTRY_REVISION, RETRIEVAL_REVISION

LEASE_REVISION = "20261124_0002"
LEASE_COLUMNS = {
    "worker_id": ("character varying", "YES"),
    "lease_token": ("uuid", "YES"),
    "heartbeat_at": ("timestamp with time zone", "YES"),
    "lease_expires_at": ("timestamp with time zone", "YES"),
    "next_retry_at": ("timestamp with time zone", "YES"),
    "attempt_count": ("integer", "NO"),
    "max_attempts": ("integer", "NO"),
}


def revision_has_leases(revision: str) -> bool:
    from alembic.script import ScriptDirectory
    try:
        scripts = ScriptDirectory(str(Path(__file__).resolve().parents[2] / "alembic"))
        return any(item.revision == LEASE_REVISION
                   for item in scripts.iterate_revisions(revision, "base"))
    except Exception:
        return False


def validate_columns(rows):
    actual = {row["column_name"]: (row["data_type"], row["is_nullable"]) for row in rows}
    incompatible = [name for name, expected in LEASE_COLUMNS.items() if actual.get(name) != expected]
    if incompatible:
        raise RuntimeError("P3_LEASE_SCHEMA_INCOMPATIBLE: " + ",".join(incompatible))


async def require_lease_schema(session) -> str:
    revision = (await session.execute(text("SELECT version_num FROM public.alembic_version"))).scalar_one()
    if not revision_has_leases(revision):
        raise RuntimeError(f"P3_SCHEMA_REVISION_UNSUPPORTED: {revision}; requires a locally known descendant of {LEASE_REVISION}")
    rows = (await session.execute(text(
        "SELECT column_name,data_type,is_nullable FROM information_schema.columns "
        "WHERE table_schema='public' AND table_name='processing_runs'"
    ))).mappings().all()
    validate_columns(rows)
    if revision in {REGISTRY_REVISION, RETRIEVAL_REVISION, *AGENT_REVISIONS} and not (await session.execute(text("""SELECT
        to_regclass('public.model_registry') IS NOT NULL
        AND to_regclass('public.model_registry_events') IS NOT NULL
    """))).scalar_one():
        raise RuntimeError("P3_MODEL_REGISTRY_SCHEMA_INCOMPATIBLE")
    if revision in {RETRIEVAL_REVISION, *AGENT_REVISIONS} and not (await session.execute(text("""SELECT
        to_regclass('public.knowledge_base_reranker_bindings') IS NOT NULL AND EXISTS (
            SELECT 1 FROM information_schema.columns WHERE table_schema='public'
            AND table_name='knowledge_base_embedding_rebuilds' AND column_name='retrieval_plan')
    """))).scalar_one():
        raise RuntimeError("P3_RETRIEVAL_BINDING_SCHEMA_INCOMPATIBLE")
    if revision in AGENT_REVISIONS and not (await session.execute(text("""SELECT
        to_regclass('public.model_identities') IS NOT NULL
        AND to_regclass('public.agent_node_model_profiles') IS NOT NULL
    """))).scalar_one():
        raise RuntimeError("P3_AGENT_MODEL_SCHEMA_INCOMPATIBLE")
    if revision in GLOBAL_DEFAULTS_REVISIONS and not (await session.execute(text("""SELECT
        to_regclass('public.system_default_models') IS NOT NULL
        AND to_regclass('public.system_default_model_events') IS NOT NULL
    """))).scalar_one():
        raise RuntimeError("P3_GLOBAL_DEFAULTS_SCHEMA_INCOMPATIBLE")
    return revision
