"""P1-04: read/patch documents, plus link/unlink KB members."""
from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db_session
from app.models.business import KnowledgeBase
from app.schemas.library_document import DocumentPage, DocumentPatch, DocumentRead, MembershipRead
from app.services import library_document_service as service

Session = Annotated[AsyncSession, Depends(get_db_session)]
RunStatus = Literal["queued", "running", "completed", "failed", "interrupted", "cancelled"]
router = APIRouter(prefix="/documents")
kb_router = APIRouter(prefix="/knowledge-bases")


@router.get("", response_model=DocumentPage, response_model_exclude_unset=True)
async def all_documents(
    session: Session,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    q: Annotated[str | None, Query(max_length=200)] = None,
    run_status: RunStatus | None = None,
    details: bool = False,
):
    return await service.list_documents(session, kb_id=None, offset=offset, limit=limit,
                                        q=q, run_status=run_status, details=details)


@router.get("/{document_id}", response_model=DocumentRead, response_model_exclude_unset=True)
async def one_document(document_id: UUID, session: Session):
    record = await service.get_document(session, document_id)
    if record is None:
        raise HTTPException(404, "Document not found")
    return record


@router.patch("/{document_id}", response_model=DocumentRead, response_model_exclude_unset=True)
async def update_document(document_id: UUID, payload: DocumentPatch, session: Session):
    record = await service.patch_document(session, document_id, payload)
    if record is None:
        raise HTTPException(404, "Document not found")
    return record


@kb_router.get("/{kb_id}/documents", response_model=DocumentPage, response_model_exclude_unset=True)
async def kb_documents(
    kb_id: UUID, session: Session,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    q: Annotated[str | None, Query(max_length=200)] = None,
    run_status: RunStatus | None = None,
    details: bool = False,
    document_id: UUID | None = None,
):
    if await session.get(KnowledgeBase, kb_id) is None:
        raise HTTPException(404, "Knowledge base not found")
    return await service.list_documents(session, kb_id=kb_id, offset=offset, limit=limit,
                                        q=q, run_status=run_status, details=details, document_id=document_id)


@kb_router.put("/{kb_id}/documents/{document_id}", response_model=MembershipRead)
async def link_document(kb_id: UUID, document_id: UUID, session: Session, response: Response):
    kb = await session.get(KnowledgeBase, kb_id)
    if kb is None:
        raise HTTPException(404, "Knowledge base not found")
    if kb.status != "active":
        raise HTTPException(409, "Knowledge base is archived")
    created = await service.attach_document(session, kb_id, document_id)
    if created is None:
        raise HTTPException(404, "Document not found")
    response.status_code = status.HTTP_201_CREATED if created else status.HTTP_200_OK
    return MembershipRead(kb_id=kb_id, document_id=document_id, created=created)


@kb_router.delete("/{kb_id}/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def unlink_document(kb_id: UUID, document_id: UUID, session: Session):
    if await session.get(KnowledgeBase, kb_id) is None:
        raise HTTPException(404, "Knowledge base not found")
    # Idempotent: already unlinked is also a successful 204.
    await service.detach_document(session, kb_id, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
