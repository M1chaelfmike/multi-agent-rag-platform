"""Persistence for run-level caption snapshots on V5 and earlier schemas."""
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.models.business import BatchDocument, KnowledgeBase, KnowledgeBaseDocument
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert


async def vector_schema_ready(conn) -> bool:
    return (await conn.execute(text("SELECT to_regclass('public.vector_index_jobs') IS NOT NULL"))).scalar_one()


async def read_caption_snapshot(session, run_id) -> dict | None:
    if not await vector_schema_ready(session):
        return None
    return (await session.execute(text(
        'SELECT config FROM processing_run_model_configs WHERE run_id=:run'), {'run': run_id})).scalar_one_or_none()


async def read_caption_snapshots(session, run_ids) -> dict:
    if not run_ids or not await vector_schema_ready(session):
        return {}
    statement = text(
        'SELECT run_id, config FROM processing_run_model_configs WHERE run_id IN :runs'
    ).bindparams(bindparam('runs', expanding=True))
    return dict((await session.execute(statement, {'runs': run_ids})).all())


async def write_caption_snapshots(session, run_ids, snapshot) -> None:
    stmt = text("""
        INSERT INTO processing_run_model_configs (run_id,config)
        SELECT id,:config FROM processing_runs WHERE id IN :runs AND status='queued'
        ON CONFLICT (run_id) DO NOTHING
    """).bindparams(bindparam('config', type_=JSONB()), bindparam('runs', expanding=True))
    await session.execute(stmt, {'runs': list(run_ids), 'config': snapshot})


async def attach_batch_documents(session, kb_id, batch_id) -> None:
    kb = await session.get(KnowledgeBase, kb_id, with_for_update=True)
    if kb is None or kb.status != 'active':
        raise ValueError('KNOWLEDGE_BASE_NOT_ACTIVE')
    ids = (await session.execute(select(BatchDocument.document_id).where(
        BatchDocument.batch_id == batch_id).distinct())).scalars().all()
    await session.execute(insert(KnowledgeBaseDocument).values(
        [{'kb_id': kb_id, 'document_id': doc_id} for doc_id in ids]).on_conflict_do_nothing())
