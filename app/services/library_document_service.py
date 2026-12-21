"""P1-04 document metadata, KB membership and local legacy PDF registration.

No MinIO writes. Existing local PDFs are registered with storage_status='pending'
until P2 uploads the original bytes and verifies the remote object.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import func, select, delete
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import BatchDocument, Document, KnowledgeBase, KnowledgeBaseDocument, ProcessingRun, SourceFile
from app.models.chunks import ChunkBuild
from app.services.document_lifecycle import retire_detached_document
from app.schemas.library_document import DocumentPage, DocumentPatch, DocumentRead


def pdf_sha256(pdf: Path) -> tuple[str, int]:
    """Hash the bytes in bounded memory, and reject obviously non-PDF input."""
    if not pdf.is_file() or pdf.is_symlink():
        raise ValueError("PDF must be a regular non-symlink file")
    digest = hashlib.sha256()
    total = 0
    with pdf.open("rb") as stream:
        if not stream.read(5).startswith(b"%PDF-"):
            raise ValueError("Input is not a PDF")
        stream.seek(0)
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def document_filename():
    return (select(BatchDocument.original_filename).where(BatchDocument.document_id == Document.id)
            .order_by(BatchDocument.created_at, BatchDocument.id).limit(1).correlate(Document).scalar_subquery())


def as_document_read(doc: Document, source: SourceFile, original_filename: str | None = None) -> DocumentRead:
    return DocumentRead(
        id=doc.id, source_file_id=source.id, sha256=source.sha256,
        size_bytes=source.size_bytes, storage_status=source.storage_status,
        title=doc.title, original_filename=original_filename, authors=doc.authors, doi=doc.doi,
        page_count=doc.page_count, language=doc.language,
        document_type=doc.document_type, metadata=doc.metadata_json,
        created_at=doc.created_at, updated_at=doc.updated_at,
    )


async def get_document(session: AsyncSession, document_id: UUID) -> DocumentRead | None:
    row = (await session.execute(
        select(Document, SourceFile, document_filename())
        .join(SourceFile, Document.source_file_id == SourceFile.id)
        .where(Document.id == document_id)
    )).one_or_none()
    return as_document_read(*row) if row else None


async def list_documents(
    session: AsyncSession, *, kb_id: UUID | None, offset: int, limit: int,
    q: str | None = None, run_status: str | None = None, details: bool = False,
    document_id: UUID | None = None,
) -> DocumentPage:
    query = select(Document, SourceFile, document_filename()).join(SourceFile, Document.source_file_id == SourceFile.id)
    count = select(func.count()).select_from(Document)
    if kb_id is not None:
        query = query.join(KnowledgeBaseDocument, KnowledgeBaseDocument.document_id == Document.id).where(
            KnowledgeBaseDocument.kb_id == kb_id
        )
        count = count.join(KnowledgeBaseDocument, KnowledgeBaseDocument.document_id == Document.id).where(
            KnowledgeBaseDocument.kb_id == kb_id
        )
    latest = (select(ProcessingRun.id, ProcessingRun.status)
              .where(ProcessingRun.document_id == Document.id)
              .order_by(ProcessingRun.created_at.desc(), ProcessingRun.id)
              .limit(1).correlate(Document))
    conditions = []
    if document_id is not None:
        conditions.append(Document.id == document_id)
    if q and q.strip():
        conditions.append(Document.title.icontains(q.strip(), autoescape=True) |
                          document_filename().icontains(q.strip(), autoescape=True))
    if run_status:
        conditions.append(latest.with_only_columns(ProcessingRun.status).scalar_subquery() == run_status)
    if conditions:
        query = query.where(*conditions)
        count = count.where(*conditions)
    total = (await session.execute(count)).scalar_one()
    if details:
        chunk_count = (select(ChunkBuild.chunk_count)
                       .where(ChunkBuild.processing_run_id == latest.with_only_columns(ProcessingRun.id).scalar_subquery(),
                              ChunkBuild.status == "completed")
                       .order_by(ChunkBuild.created_at.desc(), ChunkBuild.id)
                       .limit(1).correlate(Document).scalar_subquery())
        query = query.add_columns(latest.with_only_columns(ProcessingRun.status).scalar_subquery(), chunk_count)
    rows = (await session.execute(
        query.order_by(Document.created_at.desc(), Document.id.desc()).offset(offset).limit(limit)
    )).all()
    return DocumentPage(
        items=[as_document_read(*row[:3]).model_copy(update={
            "latest_run_status": row[3], "latest_chunk_count": row[4],
        }) if details else as_document_read(*row) for row in rows],
        total=total, offset=offset, limit=limit,
    )


async def patch_document(session: AsyncSession, document_id: UUID, payload: DocumentPatch) -> DocumentRead | None:
    doc = await session.get(Document, document_id)
    if doc is None:
        return None
    changes = payload.model_dump(exclude_unset=True)
    if "metadata" in changes:
        changes["metadata_json"] = changes.pop("metadata")
    for field, value in changes.items():
        setattr(doc, field, value)
    try:
        await session.commit()
        return await get_document(session, document_id)
    except Exception:
        await session.rollback()
        raise


async def attach_document(session: AsyncSession, kb_id: UUID, doc_id: UUID) -> bool | None:
    """Returns True when inserted, False when already linked, None if not found.

    Archived knowledge bases cannot accept new documents. Caller checks
    knowledge base status first, so existing membership stays idempotent.
    """
    doc = await session.get(Document, doc_id)
    if doc is None:
        return None
    stmt = pg_insert(KnowledgeBaseDocument).values(
        kb_id=kb_id, document_id=doc_id
    ).on_conflict_do_nothing(index_elements=["kb_id", "document_id"])
    try:
        result = await session.execute(stmt)
        await session.commit()
        return result.rowcount == 1
    except Exception:
        await session.rollback()
        raise


async def detach_document(session: AsyncSession, kb_id: UUID, doc_id: UUID) -> bool:
    try:
        await session.get(KnowledgeBase, kb_id, with_for_update=True)
        result = await session.execute(
            delete(KnowledgeBaseDocument).where(
                KnowledgeBaseDocument.kb_id == kb_id,
                KnowledgeBaseDocument.document_id == doc_id,
            )
        )
        await retire_detached_document(session, kb_id, doc_id)
        await session.commit()
        return result.rowcount > 0
    except Exception:
        await session.rollback()
        raise


async def register_existing_pdf(
    session: AsyncSession, *, sha256: str, size_bytes: int,
    legacy_batch_id: str, legacy_document_id: str,
    kb_id: UUID | None = None,
) -> tuple[DocumentRead, bool, bool, bool]:
    """Race-safe, exact-byte dedup; one SourceFile and Document per SHA256.

    The caller computes SHA256 from an existing, validated local PDF. This
    transaction ONLY registers metadata; physical object movement is P2.
    Returns record, new_source, new_document, new_membership.
    """
    if kb_id is not None:
        kb = await session.get(KnowledgeBase, kb_id)
        if kb is None:
            raise LookupError("Knowledge base not found")
        if kb.status != "active":
            raise ValueError("Cannot add a document to an archived knowledge base")
    try:
        new_source_id = uuid4()
        source_result = await session.execute(
            pg_insert(SourceFile).values(
                id=new_source_id, sha256=sha256,
                size_bytes=size_bytes, mime_type="application/pdf",
                storage_status="pending",
            ).on_conflict_do_nothing(index_elements=["sha256"])
        )
        source = (await session.execute(
            select(SourceFile).where(SourceFile.sha256 == sha256)
        )).scalar_one()
        if source.size_bytes != size_bytes:
            raise ValueError("SHA256 collision or corrupted size metadata")

        new_document_id = uuid4()
        doc_result = await session.execute(
            pg_insert(Document.__table__).values(
                id=new_document_id,
                source_file_id=source.id,
                document_type="paper",
                authors=[],
                metadata={"legacy_origin": {
                    "batch_id": legacy_batch_id,
                    "document_id": legacy_document_id,
                }},
            ).on_conflict_do_nothing(index_elements=["source_file_id"])
        )
        doc = (await session.execute(
            select(Document).where(Document.source_file_id == source.id)
        )).scalar_one()
        created_member = False
        if kb_id is not None:
            membership = await session.execute(
                pg_insert(KnowledgeBaseDocument).values(
                    kb_id=kb_id, document_id=doc.id
                ).on_conflict_do_nothing(index_elements=["kb_id", "document_id"])
            )
            created_member = membership.rowcount == 1
        await session.commit()
        record = await get_document(session, doc.id)
        assert record is not None
        return record, source_result.rowcount == 1, doc_result.rowcount == 1, created_member
    except Exception:
        await session.rollback()
        raise
