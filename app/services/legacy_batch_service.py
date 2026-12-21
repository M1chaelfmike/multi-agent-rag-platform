"""P1-05: conservative import of existing local upload batch metadata.

No MinerU, MinIO or live API changes. Existing PDFs remain on local disk.
Only complete, valid on-disk batches can be imported.  One transaction per
batch, race-safe PostgreSQL upserts, idempotent on repeated runs.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import BatchDocument, Document, SourceFile, UploadBatch
from app.services.library_document_service import pdf_sha256

HEX32 = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class LegacyUpload:
    document_id: UUID
    filename: str
    position: int
    sha256: str
    size_bytes: int


@dataclass(frozen=True)
class LegacyBatch:
    batch_id: UUID
    uploads: tuple[LegacyUpload, ...]


@dataclass(frozen=True)
class BatchScan:
    path: Path
    batch: LegacyBatch | None
    warnings: tuple[str, ...]


def _uuid32(value: object, name: str) -> UUID:
    if not isinstance(value, str) or not HEX32.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase 32-character hex identifier")
    return UUID(hex=value)


def scan_task(root: Path, path: Path, *, data_dir: Path | None = None) -> BatchScan:
    """Read task JSON and original PDFs; no DB connections or writes.

    Never auto-create rows for missing/unreadable PDF bytes: exact SHA256 is
    essential to deduplicate safely. A problematic batch is entirely skipped.
    """
    warnings: list[str] = []
    data_dir = (data_dir if data_dir is not None else root / "data").resolve()
    tasks = (data_dir / "tasks").resolve()
    uploads_root = (data_dir / "uploads").resolve()
    if path.is_symlink() or path.parent.resolve() != tasks or not path.name.endswith(".json"):
        return BatchScan(path, None, ("invalid task path",))
    try:
        batch_id = _uuid32(path.stem, "task filename")
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("task JSON must be an object")
        if _uuid32(payload.get("batch_id"), "task batch_id") != batch_id:
            raise ValueError("task filename and batch_id disagree")
        items = payload.get("documents")
        if not isinstance(items, list) or not items:
            raise ValueError("documents must be a non-empty list")
        if len(items) > 10000:
            raise ValueError("too many documents")
        batch_dir = uploads_root / path.stem
        if batch_dir.is_symlink():
            raise ValueError("symlink batch directory rejected")
        seen_doc_ids: set[UUID] = set()
        uploads: list[LegacyUpload] = []
        for position, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"documents[{position}] is not an object")
            doc_id = _uuid32(item.get("document_id"), "document_id")
            if doc_id in seen_doc_ids:
                raise ValueError("duplicate document_id inside batch")
            seen_doc_ids.add(doc_id)
            name = item.get("filename")
            if not isinstance(name, str) or not name.strip() or "\x00" in name:
                raise ValueError(f"invalid original_filename at position {position}")
            pdf = batch_dir / f"{doc_id.hex}.pdf"
            if pdf.is_symlink() or not pdf.resolve().is_relative_to(uploads_root):
                raise ValueError("symlink or escaped PDF path rejected")
            sha256, size = pdf_sha256(pdf)
            uploads.append(LegacyUpload(doc_id, name, position, sha256, size))
        return BatchScan(path, LegacyBatch(batch_id, tuple(uploads)), ())
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        warnings.append(f"{type(exc).__name__}: {exc}")
        return BatchScan(path, None, tuple(warnings))


def scan_legacy_batches(root: Path, *, data_dir: Path | None = None) -> list[BatchScan]:
    data_dir = (data_dir if data_dir is not None else root / "data").resolve()
    tasks = data_dir / "tasks"
    if not tasks.is_dir():
        raise FileNotFoundError(f"Missing legacy task directory: {tasks}")
    return [scan_task(root, task, data_dir=data_dir) for task in sorted(tasks.glob("*.json"))]


async def import_legacy_batch(session: AsyncSession, batch: LegacyBatch) -> dict[str, int]:
    """Atomic and repeatable. SQL unique constraints arbitrate concurrency.

    DB state 'legacy_registered' means historical metadata only; no claim that
    pipeline stages are runnable, finished, or original PDFs are on MinIO.
    Caller supplies a fresh session per batch and receives a committed result.
    """
    inserted = {"batches": 0, "source_files": 0, "documents": 0, "upload_occurrences": 0}
    try:
        result = await session.execute(
            pg_insert(UploadBatch).values(
                id=batch.batch_id, status="legacy_registered",
                total_documents=len(batch.uploads), completed_documents=0, failed_documents=0,
            ).on_conflict_do_nothing(index_elements=["id"])
        )
        inserted["batches"] += result.rowcount
        row = await session.get(UploadBatch, batch.batch_id)
        if row is None or row.status != "legacy_registered" or row.total_documents != len(batch.uploads):
            raise ValueError("Existing batch conflicts with legacy task metadata")

        for upload in batch.uploads:
            source_id = uuid4()
            result = await session.execute(
                pg_insert(SourceFile).values(
                    id=source_id, sha256=upload.sha256, size_bytes=upload.size_bytes,
                    mime_type="application/pdf", storage_status="pending",
                ).on_conflict_do_nothing(index_elements=["sha256"])
            )
            inserted["source_files"] += result.rowcount
            source = (await session.execute(
                select(SourceFile).where(SourceFile.sha256 == upload.sha256)
            )).scalar_one()
            if source.size_bytes != upload.size_bytes:
                raise ValueError("Existing SHA256 has incompatible byte length")

            result = await session.execute(
                pg_insert(Document.__table__).values(
                    id=uuid4(), source_file_id=source.id, authors=[], document_type="paper",
                    metadata={"legacy_origin": {"batch_id": batch.batch_id.hex,
                                                "document_id": upload.document_id.hex}},
                ).on_conflict_do_nothing(index_elements=["source_file_id"])
            )
            inserted["documents"] += result.rowcount
            doc = (await session.execute(
                select(Document).where(Document.source_file_id == source.id)
            )).scalar_one()

            result = await session.execute(
                pg_insert(BatchDocument).values(
                    id=upload.document_id, batch_id=batch.batch_id,
                    document_id=doc.id, original_filename=upload.filename,
                    position=upload.position, status="legacy_registered",
                ).on_conflict_do_nothing(index_elements=["batch_id", "position"])
            )
            inserted["upload_occurrences"] += result.rowcount
            occurrence = (await session.execute(select(BatchDocument).where(
                BatchDocument.batch_id == batch.batch_id,
                BatchDocument.position == upload.position,
            ))).scalar_one()
            if (occurrence.id != upload.document_id or occurrence.document_id != doc.id or
                occurrence.original_filename != upload.filename or
                occurrence.status != "legacy_registered"):
                raise ValueError("Existing upload occurrence conflicts with legacy task")

        await session.commit()
        return inserted
    except BaseException:
        await session.rollback()
        raise
