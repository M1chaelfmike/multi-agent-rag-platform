"""P2-03: publish *new* successful processing instances to existing MinIO + DB.

Safe transitional P2 integration. Called after seven pipeline stages have already
written `pipeline_state.json` with status=completed, but before the batch marks
this upload occurrence as completed. Failures keep all local files for retry.

Important: this layer does not claim model provenance or activate result reuse.
Persistent worker state, per-stage attempts, and crash recovery belong to P3.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import DatabaseManager, get_database_manager
from app.models.business import BatchDocument, Document, DocumentArtifact, ProcessingRun, SourceFile, UploadBatch
from app.services.legacy_artifact_storage import (
    ArtifactSpec, CompletedInstance, DEFAULT_ARTIFACT_BUCKET,
    artifacts_bucket_for, scan_completed_artifacts, upload_or_verify_file,
    upload_or_verify_bytes, artifact_key,
)
from app.services.original_pdf_storage import (
    DEFAULT_ORIGINAL_BUCKET, LocalOriginal, content_key, ensure_bucket,
    make_minio_client, originals_bucket_for, upload_or_verify_original, verify_remote,
)

HEX32 = re.compile(r'^[0-9a-f]{32}$')
SCHEMA_VERSION = 'p2_live_artifacts_v1'
UNPINNED_PREFIX = 'live-unpinned-v1:'


def stable_live_run_id(batch_id: UUID, local_doc_id: UUID) -> UUID:
    return uuid5(NAMESPACE_URL, f'cdp:live-processing:v1:{batch_id.hex}:{local_doc_id.hex}')


def live_key(local_doc_id: UUID, run_id: UUID, relative_path: str) -> str:
    """Stable, per-upload immutable key; never reuse historical instance keys."""
    if not (relative_path.startswith('mineru/') or relative_path.startswith('outputs/')):
        raise ValueError('Invalid live artifact path group')
    group, rel = relative_path.split('/', 1)
    suffix = Path(rel).suffix.lower()
    return f'live-instances/{local_doc_id.hex}/runs/{run_id}/files/{group}/' \
           f'{hashlib.sha256(relative_path.encode("utf-8")).hexdigest()}{suffix}'


def to_live_specs(instance: CompletedInstance) -> tuple[CompletedInstance, tuple[ArtifactSpec, ...]]:
    """Use P2-02 validated local inventory; publish under a fresh namespace.

    Original image references remain in the existing legacy MinIO bucket. They
    are remotely revalidated and registered without copying or overwriting.
    """
    run = stable_live_run_id(instance.batch_id, instance.legacy_document_id)
    specs = tuple(replace(s, key=live_key(instance.legacy_document_id, run, s.relative_path))
                  for s in instance.files)
    return replace(instance, run_id=run, files=specs), specs + instance.legacy_images


def make_live_manifest(instance: CompletedInstance, canonical_document_id: UUID,
                       artifacts: tuple[ArtifactSpec, ...], *, bucket: str = DEFAULT_ARTIFACT_BUCKET
                       ) -> tuple[ArtifactSpec, bytes]:
    """Sealed inventory generated *after* scanning; excludes itself."""
    entries = sorted(artifacts, key=lambda x: (x.bucket, x.key))
    if len({(a.bucket, a.key) for a in entries}) != len(entries):
        raise ValueError('Duplicate object keys in live manifest')
    payload = {
        'schema_version': SCHEMA_VERSION,
        'batch_id': instance.batch_id.hex,
        'upload_document_id': instance.legacy_document_id.hex,
        'canonical_document_id': str(canonical_document_id),
        'processing_run_id': str(instance.run_id),
        'reuse_eligible': False,
        'artifacts': [
            {'artifact_type': a.kind, 'relative_path': a.relative_path,
             'bucket': a.bucket, 'object_key': a.key, 'sha256': a.sha256,
             'size_bytes': a.size_bytes, 'content_type': a.content_type}
            for a in entries
        ],
    }
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':')) + '\n').encode('utf-8')
    digest = hashlib.sha256(raw).hexdigest()
    key = f'live-instances/{instance.legacy_document_id.hex}/runs/{instance.run_id}/artifact_manifest.json'
    spec = ArtifactSpec('artifact_manifest', 'generated/artifact_manifest.json', None,
                        digest, len(raw), bucket, key, 'application/json')
    return spec, raw


def find_completed_instance(root: Path, batch_id: str, upload_document_id: str,
                            *, bucket: str = DEFAULT_ARTIFACT_BUCKET, data_dir: Path | None = None,
                            allow_deferred_captions: bool = False) -> CompletedInstance:
    """P2 transitional scanner reuses P2-02 strict local checks.

    This currently rescans existing batches and is intended only as a bridge
    until P3 switches to DB-driven per-run inventory. Unrelated incomplete
    tasks must not be promoted to completed.
    """
    if not HEX32.fullmatch(batch_id) or not HEX32.fullmatch(upload_document_id):
        raise ValueError('Invalid batch or upload ID')
    inventory = scan_completed_artifacts(root, bucket=bucket, data_dir=data_dir,
                                         allow_deferred_captions=allow_deferred_captions)
    matching = [x for x in inventory.instances if x.batch_id.hex == batch_id
                and x.legacy_document_id.hex == upload_document_id]
    if len(matching) != 1:
        raise ValueError('Completed local instance unavailable or not uniquely identified')
    return matching[0]


async def resolve_live_document(session: AsyncSession, instance: CompletedInstance
                                ) -> tuple[UUID, UUID, str]:
    """Never mistake historical backfills for new uploads."""
    row = (await session.execute(
        select(BatchDocument, Document, SourceFile, UploadBatch)
        .join(Document, BatchDocument.document_id == Document.id)
        .join(SourceFile, Document.source_file_id == SourceFile.id)
        .join(UploadBatch, BatchDocument.batch_id == UploadBatch.id)
        .where(BatchDocument.batch_id == instance.batch_id,
               BatchDocument.id == instance.legacy_document_id,
               BatchDocument.position == instance.position)
    )).one_or_none()
    if row is None:
        raise ValueError('LIVE_UPLOAD_NOT_REGISTERED')
    occurrence, document, source, batch = row
    if (batch.status != 'local_registered' or
            occurrence.status not in ('local_registered', 'published') or
            source.sha256 != instance.original_sha256):
        raise ValueError('LIVE_UPLOAD_PROVENANCE_MISMATCH')
    return document.id, source.id, source.sha256


async def register_live_artifacts(session: AsyncSession, *, instance: CompletedInstance,
                                  document_id: UUID, specs: tuple[ArtifactSpec, ...]) -> int:
    """All-or-nothing SQL commit AFTER every MinIO object has been verified."""
    expected_sentinel = UNPINNED_PREFIX + instance.legacy_document_id.hex
    await session.execute(pg_insert(ProcessingRun).values(
        id=instance.run_id,
        document_id=document_id,
        processing_fingerprint=expected_sentinel,
        pipeline_version=f'live-processor-{instance.processor_version[:40]}',
        status='completed', quality_status=instance.quality_status,
        reuse_eligible=False,
    ).on_conflict_do_nothing(index_elements=['id']))
    run = await session.get(ProcessingRun, instance.run_id)
    if (run is None or run.document_id != document_id or
            run.processing_fingerprint != expected_sentinel or
            run.status != 'completed' or run.reuse_eligible or
            run.quality_status != instance.quality_status):
        raise ValueError('LIVE_RUN_CONFLICT')
    added = 0
    now = datetime.now(timezone.utc)
    for spec in specs:
        inserted = await session.execute(pg_insert(DocumentArtifact).values(
            id=uuid4(), document_id=document_id, processing_run_id=instance.run_id,
            artifact_type=spec.kind, bucket=spec.bucket, object_key=spec.key,
            sha256=spec.sha256, size_bytes=spec.size_bytes,
            content_type=spec.content_type, schema_version=SCHEMA_VERSION,
            status='available', verified_at=now,
        ).on_conflict_do_nothing(index_elements=['bucket', 'object_key']))
        added += inserted.rowcount
        row = (await session.execute(select(DocumentArtifact).where(
            DocumentArtifact.bucket == spec.bucket,
            DocumentArtifact.object_key == spec.key,
        ))).scalar_one()
        if (row.document_id != document_id or row.processing_run_id != instance.run_id or
                row.artifact_type != spec.kind or row.sha256 != spec.sha256 or
                row.size_bytes != spec.size_bytes or row.status != 'available' or
                row.verified_at is None):
            raise ValueError('LIVE_ARTIFACT_CONFLICT')
    return added


async def publish_completed_document(*, settings, batch_id: str, document_id: str,
                                     root: Path | None = None,
                                     manager: DatabaseManager | None = None,
                                     client=None) -> dict:
    """Publish one newly completed document; rerunnable without parsing.

    Only successfully verified remote content is published. The caller must
    treat a raised error as a failed *publication*, not as lost local parsing.
    No deletion, overwrites, bucket creation, or cache shortcut.
    """
    if root is None:
        root = Path(__file__).resolve().parents[2]
    originals_bucket = originals_bucket_for(settings)
    artifacts_bucket = artifacts_bucket_for(settings)
    instance = await asyncio.to_thread(
        find_completed_instance, root, batch_id, document_id, bucket=artifacts_bucket,
    )
    instance, specs = to_live_specs(instance)
    db = manager or get_database_manager()
    await db.probe()  # require document_rag/cdp_app identity
    async with db.session_factory() as session:
        canonical_id, source_id, source_sha = await resolve_live_document(session, instance)
    if source_sha != instance.original_sha256:
        raise ValueError('Source SHA256 mismatches completed instance')

    minio = client or make_minio_client(settings)
    # Pre-created P2-01 / P2-02 buckets are mandatory; no surprise bucket creation.
    for bucket in (originals_bucket, artifacts_bucket):
        await asyncio.to_thread(ensure_bucket, minio, bucket, allow_create=False)

    local_pdf = settings.upload_dir / batch_id / f'{document_id}.pdf'
    if local_pdf.is_symlink() or not local_pdf.is_file() or not local_pdf.resolve().is_relative_to(settings.upload_dir.resolve()):
        raise ValueError('Original PDF local path missing or unsafe')
    source_size = local_pdf.stat().st_size
    original = LocalOriginal(source_sha, source_size, local_pdf, 1)
    # First publish original if necessary. Content-addressed object is verified
    # even if DB already records it as available.
    async with db.session_factory() as session:
        async with session.begin():
            source = (await session.execute(
                select(SourceFile).where(SourceFile.id == source_id).with_for_update()
            )).scalar_one()
            if source.sha256 != source_sha or source.size_bytes != source_size:
                raise ValueError('SOURCE_FILE_METADATA_CONFLICT')
            key = content_key(source_sha)
            if source.storage_status == 'available' and (source.bucket, source.object_key) != (originals_bucket, key):
                raise ValueError('SOURCE_ALREADY_PUBLISHED_TO_OTHER_OBJECT')
            original_outcome = await asyncio.to_thread(
                upload_or_verify_original, minio, original, bucket=originals_bucket
            )
            source.storage_status = 'available'
            source.bucket = originals_bucket
            source.object_key = key

    # Existing referenced images are in the legacy image bucket; verify only.
    for image in instance.legacy_images:
        if image.bucket != settings.MINIO_BUCKET:
            raise ValueError('Unexpected image bucket in MinIO mapping')
        await asyncio.to_thread(verify_remote, minio, bucket=image.bucket,
                                key=image.key, sha256=image.sha256, size_bytes=image.size_bytes)

    new_count = 0
    reused_count = 0
    for spec in instance.files:
        outcome = await asyncio.to_thread(upload_or_verify_file, minio, spec)
        if outcome == 'UPLOADED_VERIFIED':
            new_count += 1
        else:
            reused_count += 1
    manifest_spec, manifest_raw = make_live_manifest(
        instance, canonical_id, specs, bucket=artifacts_bucket,
    )
    outcome = await asyncio.to_thread(upload_or_verify_bytes, minio, manifest_spec, manifest_raw)
    if outcome == 'UPLOADED_VERIFIED':
        new_count += 1
    else:
        reused_count += 1

    async with db.session_factory() as session:
        async with session.begin():
            # Guard against changed DB linkage since remote verification.
            check_id, check_source, check_sha = await resolve_live_document(session, instance)
            if (check_id, check_source, check_sha) != (canonical_id, source_id, source_sha):
                raise ValueError('LIVE_UPLOAD_LINKAGE_CHANGED')
            added = await register_live_artifacts(
                session, instance=instance, document_id=canonical_id, specs=specs + (manifest_spec,)
            )
    return {
        'run_id': str(instance.run_id), 'document_id': str(canonical_id),
        'local_files': len(instance.files), 'referenced_images': len(instance.legacy_images),
        'remote_uploaded': new_count, 'remote_reused': reused_count,
        'db_rows_added': added, 'original_outcome': original_outcome,
        'reuse_eligible': False,
    }
