"""P1-03 endpoints; isolated from existing upload and seven-stage APIs."""
from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBasePage,
    KnowledgeBasePatch,
    KnowledgeBaseRead,
)
from app.services import knowledge_base_service as service
from app.services.model_availability import ModelUnavailableError
from app.services.model_directory import DirectoryError
from app.services.model_registry import ModelError

router = APIRouter(prefix="/knowledge-bases")
Session = Annotated[AsyncSession, Depends(get_db_session)]


@router.post("", response_model=KnowledgeBaseRead, status_code=status.HTTP_201_CREATED)
async def create_knowledge_base(payload: KnowledgeBaseCreate, session: Session):
    try:
        kb = await service.create_knowledge_base(session, payload)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from None
    return KnowledgeBaseRead.model_validate(kb)


@router.get("", response_model=KnowledgeBasePage)
async def list_knowledge_bases(
    session: Session,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    status_filter: Annotated[Literal["active", "archived"] | None, Query(alias="status")] = None,
):
    return await service.list_knowledge_bases(
        session, offset=offset, limit=limit, status=status_filter
    )


@router.get("/{kb_id}", response_model=KnowledgeBaseRead)
async def get_knowledge_base(kb_id: UUID, session: Session):
    kb = await service.get_knowledge_base(session, kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="Knowledge base not found")
    return KnowledgeBaseRead.model_validate(kb)


@router.patch("/{kb_id}", response_model=KnowledgeBaseRead)
async def patch_knowledge_base(kb_id: UUID, payload: KnowledgeBasePatch, session: Session):
    kb = await service.get_knowledge_base(session, kb_id)
    if kb is None:
        raise HTTPException(status_code=404, detail="Knowledge base not found")
    updated = await service.update_knowledge_base(session, kb, payload)
    return KnowledgeBaseRead.model_validate(updated)


@router.delete("/{kb_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_knowledge_base(kb_id: UUID, session: Session):
    kb = await service.get_knowledge_base(session, kb_id, for_update=True)
    if kb is None:
        raise HTTPException(status_code=404, detail="Knowledge base not found")
    try:
        await service.delete_knowledge_base(session, kb)
    except service.KnowledgeBaseIndexing as exc:
        raise HTTPException(status_code=409, detail="KNOWLEDGE_BASE_INDEXING") from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
