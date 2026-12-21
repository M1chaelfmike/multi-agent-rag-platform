"""PostgreSQL visibility changes and a non-destructive global deletion preflight."""
from uuid import UUID

from sqlalchemy import text

from app.services.kb_embedding import LIFECYCLE_REVISIONS


async def lifecycle_schema_ready(conn) -> bool:
    if not (await conn.execute(text("SELECT to_regclass('public.alembic_version') IS NOT NULL"))).scalar_one():
        return False
    revision = (await conn.execute(text("SELECT version_num FROM alembic_version"))).scalar_one_or_none()
    return revision in LIFECYCLE_REVISIONS


async def retire_detached_document(conn, kb_id: UUID, doc_id: UUID) -> None:
    """Caller holds the KB row lock and commits this alongside membership removal."""
    if not await lifecycle_schema_ready(conn):
        return
    args = {"kb": kb_id, "document": doc_id}
    await conn.execute(text("""
        UPDATE knowledge_base_vector_indexes
        SET status='retired',last_error_code='INDEX_MEMBERSHIP_CHANGED',updated_at=now()
        WHERE knowledge_base_id=:kb AND document_id=:document AND status<>'retired'
    """), args)
    await conn.execute(text("""
        UPDATE vector_index_jobs j
        SET status='failed',phase='cancelled',error_code='INDEX_MEMBERSHIP_CHANGED',updated_at=now()
        FROM documents d
        WHERE j.kb_id=:kb AND d.id=:document AND j.source_file_id=d.source_file_id
          AND j.status IN ('queued','running')
    """), args)
    await conn.execute(text("""
        UPDATE auto_index_requests a
        SET status='cancelled',phase='cancelled',reason='INDEX_MEMBERSHIP_CHANGED',updated_at=now()
        FROM processing_runs r
        WHERE a.kb_id=:kb AND a.run_id=r.id AND r.document_id=:document
          AND a.status <> 'cancelled'
    """), args)


async def deletion_plan(conn, document_id: UUID) -> dict | None:
    result = (await conn.execute(text("""
        SELECT d.id,d.source_file_id,
               (SELECT count(*) FROM knowledge_base_documents WHERE document_id=d.id) AS memberships,
               (SELECT count(*) FROM batch_documents WHERE document_id=d.id) AS upload_occurrences,
               (SELECT count(*) FROM processing_runs WHERE document_id=d.id) AS processing_runs,
               (SELECT count(*) FROM processing_runs WHERE document_id=d.id
                                                        AND status IN ('queued','running')) AS active_runs,
               (SELECT count(*) FROM document_artifacts WHERE document_id=d.id) AS artifacts,
               (SELECT count(*) FROM chunk_builds WHERE document_id=d.id) AS chunk_builds,
               (SELECT count(*) FROM knowledge_base_vector_indexes x
                                JOIN knowledge_base_documents m ON m.kb_id=x.knowledge_base_id AND m.document_id=x.document_id
                                WHERE x.document_id=d.id AND x.status='ready') AS linked_indexes,
               (SELECT count(*) FROM vector_index_jobs WHERE source_file_id=d.source_file_id
                                                         AND status IN ('queued','running')) AS active_index_jobs
        FROM documents d WHERE d.id=:document
    """), {"document": document_id})).mappings().one_or_none()
    if result is None:
        return None
    blockers = [key for key in ("memberships", "active_runs", "linked_indexes", "active_index_jobs") if result[key]]
    return {"dry_run": True, **result, "logical_retirement_blockers": blockers,
            "physical_cleanup_requires_approval": True}
