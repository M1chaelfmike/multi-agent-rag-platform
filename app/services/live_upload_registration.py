"""P1-05b: register *new* local upload batches in PostgreSQL before enqueueing.

The seven-stage local pipeline remains unchanged. SQL rows are metadata-only;
no original PDF is uploaded to MinIO until P2. The DB status
'local_registered' intentionally does not claim processing completion.
"""
from __future__ import annotations

from pathlib import Path
import re
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.db.session import DatabaseManager, get_database_manager
from app.models.business import BatchDocument, Document, SourceFile, UploadBatch
from app.schemas.document import BatchRecord
from app.services.legacy_batch_service import LegacyBatch, LegacyUpload
from app.services.library_document_service import pdf_sha256

_ID = re.compile(r"^[0-9a-f]{32}$")
_STATUS = "local_registered"


def scan_saved_upload(batch: BatchRecord, settings: Settings) -> LegacyBatch:
    """Revalidate files actually saved by save_batch; zero DB access.

    This works with a customized DATA_DIR and rejects symlinks or unexpected
    paths before reading PDF bytes. Do not trust original user filenames as paths.
    """
    batch_id = batch.batch_id
    if not isinstance(batch_id, str) or not _ID.fullmatch(batch_id):
        raise ValueError("Invalid saved batch identifier")
    uploads_root = settings.upload_dir.resolve()
    folder = settings.upload_dir / batch_id
    manifest = settings.task_dir / f"{batch_id}.json"
    if folder.is_symlink() or not folder.is_dir() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Saved batch directory or task manifest missing/unsafe")

    # Ensure the in-memory batch matches the durable task manifest. Distinguish
    # duplicate upload occurrences by their unique local upload document IDs.
    durable = BatchRecord.model_validate_json(manifest.read_text(encoding="utf-8"))
    if durable.batch_id != batch_id or len(durable.documents) != len(batch.documents):
        raise ValueError("Saved task manifest differs from upload result")
    if not batch.documents or len(batch.documents) > 10000:
        raise ValueError("Empty or oversized upload batch")

    uploads: list[LegacyUpload] = []
    used: set[str] = set()
    for position, (item, persisted) in enumerate(zip(batch.documents, durable.documents)):
        doc_id = item.document_id
        if (not isinstance(doc_id, str) or not _ID.fullmatch(doc_id)
                or doc_id in used or doc_id != persisted.document_id
                or item.filename != persisted.filename):
            raise ValueError("Saved document metadata mismatch or duplicate")
        used.add(doc_id)
        pdf = folder / f"{doc_id}.pdf"
        if pdf.is_symlink() or not pdf.resolve().is_relative_to(uploads_root):
            raise ValueError("PDF symlink or escaped upload path rejected")
        sha, size = pdf_sha256(pdf)
        uploads.append(LegacyUpload(UUID(hex=doc_id), item.filename, position, sha, size))
    return LegacyBatch(UUID(hex=batch_id), tuple(uploads))


async def register_live_batch(session: AsyncSession, batch: LegacyBatch, *, commit: bool = True) -> dict[str, int]:
    """Race-safe, idempotent upserts in one DB transaction.

    After rollback, no partial batch/source/document/occurrence rows remain.
    Callers must not enqueue until this returns successfully.
    """
    inserted = {"batches": 0, "source_files": 0, "documents": 0, "upload_occurrences": 0}
    if not batch.uploads:
        raise ValueError("Empty upload batch")
    try:
        result = await session.execute(
            pg_insert(UploadBatch).values(
                id=batch.batch_id, status=_STATUS, total_documents=len(batch.uploads),
                completed_documents=0, failed_documents=0,
            ).on_conflict_do_nothing(index_elements=["id"])
        )
        inserted["batches"] += result.rowcount
        db_batch = await session.get(UploadBatch, batch.batch_id)
        if (db_batch is None or db_batch.status != _STATUS
                or db_batch.total_documents != len(batch.uploads)):
            raise ValueError("Existing batch metadata conflicts with new upload")

        for upload in batch.uploads:
            source_insert = await session.execute(
                pg_insert(SourceFile).values(
                    id=uuid4(), sha256=upload.sha256, size_bytes=upload.size_bytes,
                    mime_type="application/pdf", storage_status="pending",
                ).on_conflict_do_nothing(index_elements=["sha256"])
            )
            inserted["source_files"] += source_insert.rowcount
            source = (await session.execute(
                select(SourceFile).where(SourceFile.sha256 == upload.sha256)
            )).scalar_one()
            if source.size_bytes != upload.size_bytes:
                raise ValueError("SHA256 size inconsistency")

            doc_insert = await session.execute(
                pg_insert(Document.__table__).values(
                    id=uuid4(), source_file_id=source.id, authors=[],
                    document_type="paper", metadata={"first_seen_upload": {
                        "batch_id": batch.batch_id.hex,
                        "document_id": upload.document_id.hex,
                    }},
                ).on_conflict_do_nothing(index_elements=["source_file_id"])
            )
            inserted["documents"] += doc_insert.rowcount
            doc = (await session.execute(
                select(Document).where(Document.source_file_id == source.id)
            )).scalar_one()

            occurrence_insert = await session.execute(
                pg_insert(BatchDocument).values(
                    id=upload.document_id, batch_id=batch.batch_id,
                    document_id=doc.id, original_filename=upload.filename,
                    position=upload.position, status=_STATUS,
                ).on_conflict_do_nothing(index_elements=["batch_id", "position"])
            )
            inserted["upload_occurrences"] += occurrence_insert.rowcount
            occurrence = (await session.execute(select(BatchDocument).where(
                BatchDocument.batch_id == batch.batch_id,
                BatchDocument.position == upload.position,
            ))).scalar_one()
            if (occurrence.id != upload.document_id or occurrence.document_id != doc.id
                    or occurrence.original_filename != upload.filename
                    or occurrence.status != _STATUS):
                raise ValueError("Existing upload occurrence conflicts with saved task")

        if commit:
            await session.commit()
        return inserted
    except BaseException:
        if commit:
            await session.rollback()
        raise


async def register_saved_upload_batch(
    batch: BatchRecord, settings: Settings, *, manager: DatabaseManager | None = None,
) -> dict[str, int]:
    """Validate stored PDFs off the event loop; then commit before scheduling."""
    scanned = await run_in_threadpool(scan_saved_upload, batch, settings)
    db_manager = manager if manager is not None else get_database_manager()
    # Confirms dedicated document_rag role and database, not other projects.
    await db_manager.probe()
    async with db_manager.session_factory() as session:
        return await register_live_batch(session, scanned)
