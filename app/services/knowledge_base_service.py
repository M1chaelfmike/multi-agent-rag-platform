"""P1-03 KnowledgeBase database operations.

No tables are created here. Writes commit explicitly. The connection/session
lifecycle belongs to app.db.session.get_db_session.
"""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import KnowledgeBase
from app.core.config import get_settings
from app.services.kb_embedding import embedding_schema_ready, rebuild_pending
from app.services.model_dispatch import vector_schema_ready
from app.services.p5_vector_index import lock_key
from app.services.model_directory import DirectoryError
from app.services.retrieval_binding import choose_pair, initialize_retrieval, retrieval_schema_ready
from app.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBasePage,
    KnowledgeBasePatch,
    KnowledgeBaseRead,
)


class KnowledgeBaseIndexing(Exception):
    """An index job still needs this knowledge base."""


async def create_knowledge_base(session: AsyncSession, payload: KnowledgeBaseCreate) -> KnowledgeBase:
    kb = KnowledgeBase(
        name=payload.name,
        description=payload.description,
        settings_json=payload.settings,
        status="active",
    )
    session.add(kb)
    try:
        # The pending KB must not be flushed before its requested pair is validated.
        with session.no_autoflush:
            if await retrieval_schema_ready(session):
                pair = await choose_pair(session, get_settings(), payload.embedding_model_id, payload.reranker_model_id)
            elif payload.embedding_model_id or payload.reranker_model_id:
                raise DirectoryError("KB_RETRIEVAL_MIGRATION_REQUIRED", 503)
            else:
                pair = None
        if pair is not None:
            await session.flush()
            await initialize_retrieval(session, kb.id, pair)
        await session.commit()
        await session.refresh(kb)
        return kb
    except Exception:
        await session.rollback()
        raise


async def get_knowledge_base(session: AsyncSession, kb_id: UUID, *, for_update: bool = False) -> KnowledgeBase | None:
    return await session.get(KnowledgeBase, kb_id, with_for_update=for_update)


async def list_knowledge_bases(
    session: AsyncSession,
    *,
    offset: int,
    limit: int,
    status: str | None,
) -> KnowledgeBasePage:
    count_query = select(func.count()).select_from(KnowledgeBase)
    page_query = select(KnowledgeBase)
    if status is not None:
        condition = KnowledgeBase.status == status
        count_query = count_query.where(condition)
        page_query = page_query.where(condition)

    total = (await session.execute(count_query)).scalar_one()
    page_query = page_query.order_by(
        KnowledgeBase.created_at.desc(), KnowledgeBase.id.desc()
    ).offset(offset).limit(limit)
    records = (await session.execute(page_query)).scalars().all()
    return KnowledgeBasePage(
        items=[KnowledgeBaseRead.model_validate(kb) for kb in records],
        total=total,
        offset=offset,
        limit=limit,
    )


async def update_knowledge_base(
    session: AsyncSession,
    kb: KnowledgeBase,
    payload: KnowledgeBasePatch,
) -> KnowledgeBase:
    changes = payload.model_dump(exclude_unset=True)
    if "settings" in changes:
        changes["settings_json"] = changes.pop("settings")
    for key, value in changes.items():
        setattr(kb, key, value)
    try:
        await session.commit()
        await session.refresh(kb)
        return kb
    except Exception:
        await session.rollback()
        raise


async def delete_knowledge_base(session: AsyncSession, kb: KnowledgeBase) -> None:
    """Remove the knowledge base and its index registry in one transaction."""
    try:
        acquired = (await session.execute(text("SELECT pg_try_advisory_xact_lock(:key)"),
                                          {"key": lock_key(kb.id)})).scalar_one()
        if not acquired:
            raise KnowledgeBaseIndexing
        if await embedding_schema_ready(session) and await rebuild_pending(session, kb.id):
            raise KnowledgeBaseIndexing
        values = {"kb": kb.id}
        if await vector_schema_ready(session):
            busy = (await session.execute(text("""
                SELECT EXISTS (SELECT 1 FROM vector_index_jobs
                               WHERE kb_id=:kb AND status IN ('queued', 'running'))
            """), values)).scalar_one()
            if busy:
                raise KnowledgeBaseIndexing
            await session.execute(text("DELETE FROM vector_index_jobs WHERE kb_id=:kb"), values)
            await session.execute(text("""
                DELETE FROM vector_index_model_configs WHERE index_id IN (
                    SELECT id FROM knowledge_base_vector_indexes WHERE knowledge_base_id=:kb
                )
            """), values)
        has_indexes = (await session.execute(text(
            "SELECT to_regclass('public.knowledge_base_vector_indexes') IS NOT NULL"
        ))).scalar_one()
        if has_indexes:
            await session.execute(text("DELETE FROM knowledge_base_vector_indexes WHERE knowledge_base_id=:kb"), values)
        await session.delete(kb)
        await session.commit()
    except Exception:
        await session.rollback()
        raise
