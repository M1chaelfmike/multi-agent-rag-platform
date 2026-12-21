"""P3-02b: lease-fenced publication for already completed local pipeline files.

Does not change the tested P2 legacy publication path. This is a separate
worker-specific entrypoint for a P3 queued/running ProcessingRun. Remote MinIO
writes are verified before the *atomic*, token-guarded PostgreSQL finalization.
No call here automatically enables processing-result reuse.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import BatchDocument, DocumentArtifact, ProcessingRun, SourceFile, UploadBatch
from app.services.processing_job_lease import ClaimedRun, finish_run
from app.services.live_artifact_publication import (
    find_completed_instance, live_key, make_live_manifest, resolve_live_document,
    stable_live_run_id, to_live_specs,
)
from app.services.legacy_artifact_storage import (
    ArtifactSpec, DEFAULT_ARTIFACT_BUCKET, artifacts_bucket_for,
    upload_or_verify_bytes, upload_or_verify_file,
)
from app.services.original_pdf_storage import (
    DEFAULT_ORIGINAL_BUCKET, LocalOriginal, content_key, ensure_bucket,
    make_minio_client, originals_bucket_for, upload_or_verify_original, verify_remote,
)
from app.services.p3_durable_queue import LIVE_PIPELINE_VERSIONS
from app.services.live_artifact_publication import UNPINNED_PREFIX


class LeaseLost(RuntimeError):
    """Current worker no longer owns a non-expired lease."""


async def _lock_owned(session: AsyncSession, claim: ClaimedRun) -> ProcessingRun:
    """DB clock + row lock, always inside the caller's explicit transaction."""
    now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    run = (await session.execute(
        select(ProcessingRun).where(
            ProcessingRun.id == claim.run_id,
            ProcessingRun.document_id == claim.document_id,
            ProcessingRun.status == 'running',
            ProcessingRun.worker_id == claim.worker_id,
            ProcessingRun.lease_token == claim.lease_token,
            ProcessingRun.lease_expires_at > now,
            ProcessingRun.pipeline_version.in_(LIVE_PIPELINE_VERSIONS),
        ).with_for_update()
    )).scalar_one_or_none()
    if run is None:
        raise LeaseLost('P3_LEASE_NOT_OWNED')
    return run


async def validate_owner(session: AsyncSession, claim: ClaimedRun) -> None:
    """Read-only check before an expensive external operation."""
    now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    found = (await session.execute(select(ProcessingRun.id).where(
        ProcessingRun.id == claim.run_id,
        ProcessingRun.document_id == claim.document_id,
        ProcessingRun.status == 'running',
        ProcessingRun.worker_id == claim.worker_id,
        ProcessingRun.lease_token == claim.lease_token,
        ProcessingRun.lease_expires_at > now,
        ProcessingRun.pipeline_version.in_(LIVE_PIPELINE_VERSIONS),
    ))).scalar_one_or_none()
    if found is None:
        raise LeaseLost('P3_LEASE_NOT_OWNED')


async def resolve_claim_occurrence(session: AsyncSession, claim: ClaimedRun) -> tuple[UUID, UUID]:
    """Resolve an upload occurrence by exact stable P2/P3 Run ID.

    No source path or batch ID is derived from user input; only registered live
    batches are eligible. A canonical Document may appear in many batches.
    """
    await validate_owner(session, claim)
    rows = (await session.execute(
        select(BatchDocument, UploadBatch).join(UploadBatch, UploadBatch.id == BatchDocument.batch_id)
        .where(BatchDocument.document_id == claim.document_id,
               BatchDocument.status == 'local_registered',
               UploadBatch.status == 'local_registered')
    )).all()
    matched = [(o.batch_id, o.id) for o, _batch in rows
               if stable_live_run_id(o.batch_id, o.id) == claim.run_id]
    if len(matched) != 1:
        raise ValueError('P3_RUN_UNMAPPED_OR_AMBIGUOUS')
    batch_id, local_id = matched[0]
    run = await session.get(ProcessingRun, claim.run_id)
    if run.processing_fingerprint != UNPINNED_PREFIX + local_id.hex:
        raise ValueError('P3_FINGERPRINT_MISMATCH')
    return batch_id, local_id


async def finalize_claimed_artifacts(session: AsyncSession, *, claim: ClaimedRun,
                                     quality_status: str, specs: tuple[ArtifactSpec, ...]) -> int:
    """All-or-nothing: verify ownership; insert verified artifacts; finish SAME Run.

    Caller MUST use `async with session.begin()` and commit this transaction;
    artifact specs MUST represent files whose remote SHA256 was verified just
    before this call. Any ownership/metadata error rolls back all inserted rows.
    """
    if quality_status not in ('passed', 'needs_review'):
        raise ValueError('P3_INVALID_QUALITY_STATUS')
    mandatory = frozenset((
        'artifact_manifest', 'result_zip', 'result_manifest', 'minio_manifest',
        'caption_manifest', 'content_list_v2', 'middle_json',
        'final_markdown', 'quality_report',
    ))
    if not mandatory.issubset({x.kind for x in specs}):
        raise ValueError('P3_MISSING_REQUIRED_VERIFIED_ARTIFACTS')
    if len({(x.bucket, x.key) for x in specs}) != len(specs):
        raise ValueError('P3_DUPLICATE_ARTIFACT_KEY')
    await _lock_owned(session, claim)
    now = datetime.now(timezone.utc)
    added = 0
    for spec in specs:
        if len(spec.sha256) != 64 or spec.size_bytes < 0:
            raise ValueError('P3_INVALID_ARTIFACT')
        result = await session.execute(pg_insert(DocumentArtifact).values(
            id=uuid4(), document_id=claim.document_id, processing_run_id=claim.run_id,
            artifact_type=spec.kind, bucket=spec.bucket, object_key=spec.key,
            sha256=spec.sha256, size_bytes=spec.size_bytes,
            content_type=spec.content_type, schema_version='p2_live_artifacts_v1',
            status='available', verified_at=now,
        ).on_conflict_do_nothing(index_elements=['bucket', 'object_key']))
        added += result.rowcount
        row = (await session.execute(select(DocumentArtifact).where(
            DocumentArtifact.bucket == spec.bucket,
            DocumentArtifact.object_key == spec.key,
        ))).scalar_one()
        if (row.document_id != claim.document_id or row.processing_run_id != claim.run_id or
                row.artifact_type != spec.kind or row.sha256 != spec.sha256 or
                row.size_bytes != spec.size_bytes or row.status != 'available' or row.verified_at is None):
            raise ValueError('P3_ARTIFACT_CONFLICT')
    if not await finish_run(session, run_id=claim.run_id, worker_id=claim.worker_id,
                            lease_token=claim.lease_token, publication_verified=True,
                            quality_status=quality_status):
        raise LeaseLost('P3_LEASE_LOST_BEFORE_FINISH')
    return added


async def publish_claimed_document(*, claim: ClaimedRun, settings,
                                   manager, root: Path | None = None, client=None) -> dict:
    """Complete P3 publication using P2's immutable remote object storage helpers.

    For retries this function is safe to invoke repeatedly while the same run
    has been re-claimed under a *new* token; immutable keys may be reused only
    if remotely read-back SHA256/size matches expected bytes.
    """
    if root is None:
        root = Path(__file__).resolve().parents[2]
    originals_bucket = originals_bucket_for(settings)
    artifacts_bucket = artifacts_bucket_for(settings)
    await manager.probe()
    async with manager.session_factory() as session:
        batch_id, local_id = await resolve_claim_occurrence(session, claim)
    from app.services.infrastructure_clients import active_infrastructure

    managed = active_infrastructure.get() is not None
    instance = await asyncio.to_thread(
        find_completed_instance, root, batch_id.hex, local_id.hex, bucket=artifacts_bucket,
        data_dir=settings.DATA_DIR if managed else None, allow_deferred_captions=managed,
    )
    instance, specs = to_live_specs(instance)
    if instance.run_id != claim.run_id:
        raise ValueError('P3_RUN_ID_MISMATCH')
    async with manager.session_factory() as session:
        await validate_owner(session, claim)
        canonical_id, source_id, sha = await resolve_live_document(session, instance)
    if canonical_id != claim.document_id or sha != instance.original_sha256:
        raise ValueError('P3_DOCUMENT_SOURCE_MISMATCH')
    minio = client or make_minio_client(settings)
    for bucket in (originals_bucket, artifacts_bucket):
        await asyncio.to_thread(ensure_bucket, minio, bucket, allow_create=False)

    local_pdf = settings.upload_dir / batch_id.hex / (local_id.hex + '.pdf')
    if (local_pdf.is_symlink() or not local_pdf.is_file() or
            not local_pdf.resolve().is_relative_to(settings.upload_dir.resolve())):
        raise ValueError('P3_UNSAFE_OR_MISSING_PDF')
    original = LocalOriginal(sha, local_pdf.stat().st_size, local_pdf, 1)
    original_outcome = await asyncio.to_thread(
        upload_or_verify_original, minio, original, bucket=originals_bucket)
    # Shared SourceFile is updated only after successful remote verification.
    async with manager.session_factory() as session:
        async with session.begin():
            await _lock_owned(session, claim)
            source = (await session.execute(
                select(SourceFile).where(SourceFile.id == source_id).with_for_update()
            )).scalar_one()
            if source.sha256 != sha or source.size_bytes != original.size_bytes:
                raise ValueError('P3_SOURCE_METADATA_CONFLICT')
            expected = (originals_bucket, content_key(sha))
            if source.storage_status == 'available' and (source.bucket, source.object_key) != expected:
                raise ValueError('P3_SOURCE_REMOTE_LOCATION_CONFLICT')
            source.storage_status = 'available'
            source.bucket, source.object_key = expected

    for spec in instance.legacy_images:
        async with manager.session_factory() as session:
            await validate_owner(session, claim)
        if spec.bucket != settings.MINIO_BUCKET:
            raise ValueError('P3_UNEXPECTED_IMAGE_BUCKET')
        await asyncio.to_thread(verify_remote, minio, bucket=spec.bucket, key=spec.key,
                                sha256=spec.sha256, size_bytes=spec.size_bytes)
    uploaded = reused = 0
    for spec in instance.files:
        async with manager.session_factory() as session:
            await validate_owner(session, claim)
        outcome = await asyncio.to_thread(upload_or_verify_file, minio, spec)
        if outcome == 'UPLOADED_VERIFIED': uploaded += 1
        else: reused += 1
    manifest_spec, manifest_raw = make_live_manifest(
        instance, canonical_id, specs, bucket=artifacts_bucket,
    )
    async with manager.session_factory() as session:
        await validate_owner(session, claim)
    outcome = await asyncio.to_thread(upload_or_verify_bytes, minio, manifest_spec, manifest_raw)
    if outcome == 'UPLOADED_VERIFIED': uploaded += 1
    else: reused += 1
    async with manager.session_factory() as session:
        async with session.begin():
            # Last point of authority: atomically publish and finish the run.
            await _lock_owned(session, claim)
            changed_id, changed_source, changed_sha = await resolve_live_document(session, instance)
            if (changed_id, changed_source, changed_sha) != (canonical_id, source_id, sha):
                raise ValueError('P3_LIVE_LINK_CHANGED')
            added = await finalize_claimed_artifacts(
                session, claim=claim, quality_status=instance.quality_status,
                specs=specs + (manifest_spec,))
    return {
        'run_id': str(claim.run_id), 'document_id': str(claim.document_id),
        'db_rows_added': added, 'remote_uploaded': uploaded, 'remote_reused': reused,
        'original_outcome': original_outcome, 'reuse_eligible': False,
    }
