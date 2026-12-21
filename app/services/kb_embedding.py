"""Persistent identity of the vector space used by a knowledge base."""
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB


EMBEDDING_REVISION = "20261130_0006"
AUTO_INDEX_REVISION = "20261130_0007"
LIFECYCLE_REVISION = "20261130_0008"
KEYWORD_REVISION = "20261130_0009"
OPERATIONS_REVISION = "20261130_0010"
REGISTRY_REVISION = "20261130_0011"
RETRIEVAL_REVISION = "20261130_0012"
AGENT_MODELS_REVISION = "20261210_0013"
WORKFLOW_BINDINGS_REVISION = "20261210_0014"
GLOBAL_DEFAULTS_REVISION = "20261210_0015"
DYNAMIC_CONFIGURATION_REVISION = "20261211_0016"
MODEL_REGISTRY_ARCHIVE_REVISION = "20261212_0017"
GLOBAL_DEFAULTS_REVISIONS = (GLOBAL_DEFAULTS_REVISION, DYNAMIC_CONFIGURATION_REVISION,
                             MODEL_REGISTRY_ARCHIVE_REVISION)
AGENT_REVISIONS = (AGENT_MODELS_REVISION, WORKFLOW_BINDINGS_REVISION, *GLOBAL_DEFAULTS_REVISIONS)
LIFECYCLE_REVISIONS = (LIFECYCLE_REVISION, KEYWORD_REVISION, OPERATIONS_REVISION, REGISTRY_REVISION,
                       RETRIEVAL_REVISION, *AGENT_REVISIONS)
EMBEDDING_REVISIONS = (EMBEDDING_REVISION, AUTO_INDEX_REVISION, *LIFECYCLE_REVISIONS)


async def embedding_schema_ready(conn) -> bool:
    result = await conn.execute(text("SELECT to_regclass('public.knowledge_base_embedding_configs') IS NOT NULL"))
    return result.scalar_one()


async def read_binding(conn, kb_id):
    result = await conn.execute(text("SELECT config FROM knowledge_base_embedding_configs WHERE kb_id=:kb"),
                                {"kb": kb_id})
    return result.scalar_one_or_none()


async def write_binding(conn, kb_id, snapshot):
    stmt = text("""
        INSERT INTO knowledge_base_embedding_configs (kb_id, config) VALUES (:kb, :config)
        ON CONFLICT (kb_id) DO UPDATE SET config=EXCLUDED.config, updated_at=now()
    """).bindparams(bindparam("config", type_=JSONB()))
    await conn.execute(stmt, {"kb": kb_id, "config": snapshot})


async def rebuild_pending(conn, kb_id) -> bool:
    result = await conn.execute(text("""
        SELECT EXISTS (SELECT 1 FROM knowledge_base_embedding_rebuilds
                       WHERE kb_id=:kb AND status IN ('queued','running'))
    """), {"kb": kb_id})
    return result.scalar_one()


async def require_index_binding(conn, kb_id, snapshot, *, initialize: bool = False):
    if not await embedding_schema_ready(conn):
        return
    if await rebuild_pending(conn, kb_id):
        raise ValueError("KB_EMBEDDING_REBUILD_IN_PROGRESS")
    current = await read_binding(conn, kb_id)
    if current is None:
        if initialize:
            await write_binding(conn, kb_id, snapshot)
    elif current["fingerprint"] != snapshot["fingerprint"]:
        raise ValueError("KB_EMBEDDING_MISMATCH")
