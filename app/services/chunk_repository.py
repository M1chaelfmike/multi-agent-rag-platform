"""P5-01: verified final Markdown -> PostgreSQL ChunkBuild/DocumentChunk.

Deliberately NOT part of the seven-stage processing pipeline; explicit CLI
execution only. This module does not call MinerU/VLM/Embedding/Milvus.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from uuid import UUID, uuid5, NAMESPACE_URL

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.models.business import Document, DocumentArtifact, ProcessingRun, SourceFile
from app.models.chunks import ChunkBuild, DocumentChunk
from app.services.chunk_processor import ChunkConfig, chunk_markdown, preview_stats

MAX_MARKDOWN_BYTES = 32 * 1024 * 1024


def _read_minio_artifact_verified(client, artifact: DocumentArtifact) -> str:
    """Fetch & verify entire immutable MinIO artifact, never trust ETag.

    Bytes are capped. Close+release HTTP connection even on failures.
    """
    if artifact.size_bytes < 1 or artifact.size_bytes > MAX_MARKDOWN_BYTES:
        raise ValueError('P5_MARKDOWN_SIZE_NOT_SUPPORTED')
    obj = client.get_object(artifact.bucket, artifact.object_key)
    buf = bytearray()
    digest = hashlib.sha256()
    try:
        for b in obj.stream(1024 * 1024):
            buf.extend(b)
            if len(buf) > MAX_MARKDOWN_BYTES or len(buf) > artifact.size_bytes:
                raise ValueError('P5_MARKDOWN_SIZE_MISMATCH')
            digest.update(b)
    finally:
        obj.close()
        obj.release_conn()
    if len(buf) != artifact.size_bytes or digest.hexdigest() != artifact.sha256:
        raise ValueError('P5_REMOTE_ARTIFACT_SHA256_MISMATCH')
    return bytes(buf).decode('utf-8-sig')


async def list_completed_final_markdown(db, limit: int = 15) -> list[dict]:
    await db.probe()
    async with db.session_factory() as session:
        rows = (await session.execute(
            select(ProcessingRun.id, ProcessingRun.document_id, ProcessingRun.finished_at,
                   Document.title, SourceFile.sha256)
            .join(Document, Document.id == ProcessingRun.document_id)
            .join(SourceFile, SourceFile.id == Document.source_file_id)
            .where(ProcessingRun.status == 'completed',
                   select(DocumentArtifact.id).where(
                       DocumentArtifact.processing_run_id == ProcessingRun.id,
                       DocumentArtifact.artifact_type == 'final_markdown',
                       DocumentArtifact.status == 'available',
                       DocumentArtifact.verified_at.is_not(None)
                   ).exists())
            .order_by(ProcessingRun.finished_at.desc().nullslast())
            .limit(limit)
        )).all()
    return [dict(run_id=str(x[0]), document_id=str(x[1]), finished_at=str(x[2]),
                 title=x[3], pdf_sha256=x[4]) for x in rows]


async def load_final_markdown(db, *, run_id: UUID, minio_client) -> tuple[DocumentArtifact, str]:
    await db.probe()
    async with db.session_factory() as session:
        run = await session.get(ProcessingRun, run_id)
        if run is None or run.status != 'completed':
            raise ValueError('P5_RUN_NOT_COMPLETED')
        matches = (await session.execute(select(DocumentArtifact).where(
            DocumentArtifact.processing_run_id == run_id,
            DocumentArtifact.document_id == run.document_id,
            DocumentArtifact.artifact_type == 'final_markdown',
            DocumentArtifact.status == 'available',
            DocumentArtifact.verified_at.is_not(None),
        ))).scalars().all()
        if len(matches) != 1:
            raise ValueError('P5_FINAL_MARKDOWN_MISSING_OR_AMBIGUOUS')
        artifact = matches[0]
    markdown = await asyncio.to_thread(_read_minio_artifact_verified, minio_client, artifact)
    return artifact, markdown


async def build_chunks_for_run(db, *, run_id: UUID, minio_client, config: ChunkConfig,
                               apply: bool = False) -> dict:
    """Dry-run default; atomic DB insert on --apply, skip existing exact run/config.

    A new repeated-upload ProcessingRun can have its own chunk set. This does
    NOT create any vectors; KB/PDF SHA256 dedup belongs to the later indexer.
    """
    artifact, markdown = await load_final_markdown(db, run_id=run_id, minio_client=minio_client)
    chunks = chunk_markdown(markdown, config)
    if not chunks:
        raise ValueError('P5_EMPTY_MARKDOWN_CHUNKS_REFUSED')
    output = {'processing_run_id': str(run_id), 'document_id': str(artifact.document_id),
              'artifact_id': str(artifact.id), 'markdown_sha256': artifact.sha256,
              'config_sha256': config.fingerprint(), 'chunker_version': config.version,
              'dry_run': not apply, **preview_stats(chunks),
              'sample_chunks': [
                  {'index': c.index, 'heading_path': list(c.heading_path), 'chars': len(c.text),
                   'kind': list(c.block_kinds), 'line_range': [c.start_line, c.end_line],
                   'preview': c.text[:160]}
                  for c in chunks[:3]
              ]}
    if not apply:
        output['result'] = 'PREVIEW_ONLY'
        return output
    build_id = uuid5(NAMESPACE_URL, f'cdp:p5:chunk-build:{run_id}:{config.version}:{config.fingerprint()}')
    async with db.session_factory() as session:
        async with session.begin():
            # Recheck completion and artifact identity at commit time.
            run = (await session.execute(select(ProcessingRun).where(
                ProcessingRun.id == run_id).with_for_update())).scalar_one()
            if run.status != 'completed' or run.document_id != artifact.document_id:
                raise ValueError('P5_RUN_CHANGED_DURING_BUILD')
            current_artifact = await session.get(DocumentArtifact, artifact.id)
            if (current_artifact is None or current_artifact.sha256 != artifact.sha256
                    or current_artifact.status != 'available'
                    or current_artifact.processing_run_id != run_id):
                raise ValueError('P5_ARTIFACT_CHANGED_DURING_BUILD')
            inserted = await session.execute(pg_insert(ChunkBuild).values(
                id=build_id, document_id=artifact.document_id, processing_run_id=run_id,
                source_artifact_id=artifact.id, markdown_sha256=artifact.sha256,
                chunker_version=config.version, config_sha256=config.fingerprint(),
                config_json={'max_chars': config.max_chars, 'min_chars': config.min_chars},
                status='completed', chunk_count=len(chunks),
            ).on_conflict_do_nothing(index_elements=[
                'processing_run_id', 'chunker_version', 'config_sha256'
            ]).returning(ChunkBuild.id))
            created = inserted.scalar_one_or_none() is not None
            if created:
                await session.execute(pg_insert(DocumentChunk), [
                    dict(
                        id=uuid5(NAMESPACE_URL, f'cdp:p5:chunk:{build_id}:{c.index}'),
                        chunk_build_id=build_id, chunk_index=c.index, chunk_text=c.text,
                        content_sha256=c.content_sha256, heading_path=list(c.heading_path),
                        block_kinds=list(c.block_kinds), source_start_line=c.start_line,
                        source_end_line=c.end_line, is_oversized=c.is_oversized,
                        char_count=len(c.text),
                    ) for c in chunks
                ])
            else:
                existing = (await session.execute(select(ChunkBuild).where(
                    ChunkBuild.processing_run_id == run_id,
                    ChunkBuild.chunker_version == config.version,
                    ChunkBuild.config_sha256 == config.fingerprint(),
                ).with_for_update())).scalar_one()
                if (existing.id != build_id or existing.document_id != artifact.document_id
                        or existing.source_artifact_id != artifact.id
                        or existing.markdown_sha256 != artifact.sha256
                        or existing.chunk_count != len(chunks)):
                    raise ValueError('P5_EXISTING_CHUNK_BUILD_CONFLICT')
                existing_chunks = (await session.execute(select(DocumentChunk).where(
                    DocumentChunk.chunk_build_id == build_id
                ).order_by(DocumentChunk.chunk_index))).scalars().all()
                if (len(existing_chunks) != len(chunks) or any(
                    old.chunk_index != new.index or old.content_sha256 != new.content_sha256
                    or old.chunk_text != new.text
                    for old, new in zip(existing_chunks, chunks)
                )):
                    raise ValueError('P5_EXISTING_CHUNKS_INCOMPLETE_OR_MODIFIED')
    output['dry_run'] = False
    output['chunk_build_id'] = str(build_id)
    output['result'] = 'CREATED' if created else 'ALREADY_EXISTS_VERIFIED'
    return output
