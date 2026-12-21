"""Register one existing local PDF by legacy batch/document IDs (P1-04).

Dry-run by default. --apply explicitly authorizes metadata-only PostgreSQL
writes; the original file is never moved/deleted, nor uploaded to MinIO.
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import re
import sys
from uuid import UUID

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.library_document_service import pdf_sha256, register_existing_pdf


def resolve_original(root: Path, batch_id: str, document_id: str) -> Path:
    for value in (batch_id, document_id):
        if not re.fullmatch(r"[0-9a-f]{32}", value):
            raise ValueError("Batch/document identifiers must be lowercase 32-hex strings")
    uploads = (root / "data" / "uploads").resolve()
    batch_dir = uploads / batch_id
    pdf = batch_dir / f"{document_id}.pdf"
    if batch_dir.is_symlink() or pdf.is_symlink() or not pdf.resolve().is_relative_to(uploads):
        raise ValueError("Symlink or path outside local uploads directory")
    if not pdf.is_file():
        raise FileNotFoundError(f"Original PDF not found: {pdf}")
    return pdf


async def apply_registration(sha256: str, size: int, batch: str, document: str, kb_id: UUID | None):
    from app.db.session import DatabaseManager
    from app.db.settings import DatabaseSettings

    manager = DatabaseManager(DatabaseSettings())
    try:
        await manager.probe()  # refuses wrong database or role
        async with manager.session_factory() as session:
            record, source_added, document_added, linked = await register_existing_pdf(
                session,
                sha256=sha256,
                size_bytes=size,
                legacy_batch_id=batch,
                legacy_document_id=document,
                kb_id=kb_id,
            )
            print(f"REGISTERED=true document_id={record.id} source_id={record.source_file_id}")
            print(f"new_source={source_added} new_document={document_added} new_membership={linked}")
            print(f"storage_status={record.storage_status} (original PDF still local; P2 uploads to MinIO)")
    finally:
        await manager.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--batch", required=True, help="Legacy batch UUID in 32-hex format")
    parser.add_argument("--document", required=True, help="Legacy document UUID in 32-hex format")
    parser.add_argument("--kb-id", type=UUID, help="Optional existing active knowledge base UUID")
    parser.add_argument("--apply", action="store_true", help="Write metadata to document_rag")
    args = parser.parse_args()
    pdf = resolve_original(args.root.resolve(), args.batch, args.document)
    sha, size = pdf_sha256(pdf)
    print(f"PDF SHA256={sha} bytes={size}")
    if not args.apply:
        print("DRY_RUN=true no database connection or writes (add --apply to register)")
        return
    asyncio.run(apply_registration(sha, size, args.batch, args.document, args.kb_id))


if __name__ == "__main__":
    main()
