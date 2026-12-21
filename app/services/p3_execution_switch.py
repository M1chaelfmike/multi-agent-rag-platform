"""P3-02c opt-in dispatch and DB-derived batch status.

Default legacy, never schedules a GPU job merely by importing this module.

P2/P3 currently resolves upload occurrences only while both UploadBatch and
BatchDocument remain 'local_registered'.  Therefore we deliberately leave
those provenance columns unchanged.  Visible status is derived from the
per-occurrence ProcessingRun; completed/failed counters can be materialized
without changing the provenance state.
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.db.session import get_database_manager
from app.core.config import get_settings
from app.services.auto_index import record_auto_index_requests
from app.services.kb_embedding import embedding_schema_ready, read_binding
from app.services.live_upload_registration import register_live_batch, scan_saved_upload
from app.services.model_availability import ModelUnavailableError
from app.services.model_dispatch import attach_batch_documents, vector_schema_ready, write_caption_snapshots
from app.services.default_models import resolve_global_default_vlm
from app.services.model_directory import DirectoryError, registry_ready, resolve_locked_model, select_business
from app.services.model_registry import caption_snapshot
from app.models.business import BatchDocument, DocumentArtifact, ProcessingRun, UploadBatch
from app.services.live_artifact_publication import stable_live_run_id
from app.services.p3_durable_queue import LIVE_PIPELINE_VERSIONS, enqueue_registered_live_batch

_ID = re.compile(r'^[0-9a-f]{32}$')
_MODE_ENV = 'CDP_P3_EXECUTION_MODE'
_NEW_MODE_ENV = 'CDP_EXECUTION_MODE'


def get_execution_mode() -> str:
    from app.core.config_loader import is_yaml_mode_enabled, load_config

    if _NEW_MODE_ENV in os.environ:
        value = os.environ[_NEW_MODE_ENV].strip().lower()
    elif _MODE_ENV in os.environ:
        value = os.environ[_MODE_ENV].strip().lower()
    elif is_yaml_mode_enabled():
        value = load_config().execution_mode.strip().lower()
    else:
        value = 'legacy'
    if value not in ('legacy', 'durable'):
        raise RuntimeError(f'{_MODE_ENV} must be legacy or durable')
    return value


def _uuid(value: str) -> UUID:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise HTTPException(status_code=422, detail='Invalid batch/document identifier')
    return UUID(hex=value)


async def _read_p3_batch(session: AsyncSession, bid: UUID) -> dict | None:
    """None iff this batch is not P3-managed; never adopt legacy P2 runs."""
    batch = await session.get(UploadBatch, bid)
    if batch is None:
        return None
    occurrences = (await session.execute(
        select(BatchDocument).where(BatchDocument.batch_id == bid)
        .order_by(BatchDocument.position, BatchDocument.id)
    )).scalars().all()
    if not occurrences:
        return None
    run_ids = [stable_live_run_id(bid, row.id) for row in occurrences]
    runs = (await session.execute(
        select(ProcessingRun).where(ProcessingRun.id.in_(run_ids))
    )).scalars().all()
    by_id = {run.id: run for run in runs}
    # A completed P2 run alone is not proof that P3 controls this batch.
    if not any(run.pipeline_version in LIVE_PIPELINE_VERSIONS for run in runs):
        return None
    if len(runs) != len(occurrences):
        # Fail closed: a half-enqueued batch must not fall back to the legacy GPU.
        raise RuntimeError('P3_INCOMPLETE_DURABLE_BATCH')
    docs: list[dict] = []
    for row, run_id in zip(occurrences, run_ids):
        run = by_id[run_id]
        if run.document_id != row.document_id:
            raise RuntimeError('P3_BATCH_DOCUMENT_ID_CONFLICT')
        if run.pipeline_version not in LIVE_PIPELINE_VERSIONS and not (
            run.status == 'completed' and run.pipeline_version.startswith('live-processor-')
        ):
            raise RuntimeError('P3_UNEXPECTED_RUN_PIPELINE_VERSION')
        docs.append({
            'document_id': row.id.hex,
            'filename': row.original_filename,
            'status': run.status,
            'run_id': str(run_id),
            'attempt_count': run.attempt_count,
            'max_attempts': run.max_attempts,
            'quality_status': run.quality_status,
            'error': run.error_message,
            'next_retry_at': run.next_retry_at.isoformat() if run.next_retry_at else None,
        })
    completed = sum(x['status'] == 'completed' for x in docs)
    failed = sum(x['status'] in ('failed', 'cancelled') for x in docs)
    running = sum(x['status'] == 'running' for x in docs)
    terminal = completed + failed
    if terminal == len(docs):
        status = 'completed' if failed == 0 else ('failed' if completed == 0 else 'partial_failed')
    elif running:
        status = 'running'
    else:
        status = 'queued'
    return {
        'batch_id': bid.hex,
        'status': status,
        'processing_backend': 'p3_postgres_worker',
        'total_documents': len(docs),
        'processed_documents': terminal,
        'completed_documents': completed,
        'failed_documents': failed,
        'needs_review_documents': sum(x['status'] == 'completed' and x['quality_status'] == 'needs_review' for x in docs),
        'current_document_id': next((x['document_id'] for x in docs if x['status'] == 'running'), None),
        'documents': docs,
    }


async def get_durable_batch_status(batch_id: str) -> dict | None:
    bid = _uuid(batch_id)
    db = get_database_manager()
    async with db.session_factory() as session:
        return await _read_p3_batch(session, bid)


async def get_durable_document_status(batch_id: str, document_id: str) -> dict | None:
    _uuid(document_id)
    snapshot = await get_durable_batch_status(batch_id)
    if snapshot is None:
        return None
    doc = next((x for x in snapshot['documents'] if x['document_id'] == document_id), None)
    if doc is None:
        raise HTTPException(status_code=404, detail='Document is not in the durable batch')
    return {'batch_id': batch_id, 'document_id': document_id,
            'processing_backend': snapshot['processing_backend'], **doc}


async def require_durable_result_ready(batch_id: str, document_id: str) -> None:
    """A local final.md alone is NOT enough; require fenced DB publication."""
    doc = await get_durable_document_status(batch_id, document_id)
    if doc is None:
        return
    if doc['status'] != 'completed':
        raise HTTPException(status_code=409, detail='Durable result has not been published')
    db = get_database_manager()
    async with db.session_factory() as session:
        found = (await session.execute(select(DocumentArtifact.id).where(
            DocumentArtifact.processing_run_id == UUID(doc['run_id']),
            DocumentArtifact.artifact_type == 'final_markdown',
            DocumentArtifact.status == 'available',
            DocumentArtifact.verified_at.is_not(None),
        ).limit(1))).scalar_one_or_none()
    if found is None:
        raise HTTPException(status_code=409, detail='Durable result lacks verified final Markdown artifact')


def _managed_infrastructure_active() -> bool:
    from app.services.infrastructure_clients import active_infrastructure

    return active_infrastructure.get() is not None


async def _enqueue_durable(batch_id: str, *, model_config: dict | None = None, kb_id: UUID | None = None,
                           auto_index_upload=None) -> dict:
    bid = _uuid(batch_id)
    db = get_database_manager()
    await db.probe()
    async with db.session_factory() as session:
        async with session.begin():
            if auto_index_upload is not None:
                await register_live_batch(session, auto_index_upload, commit=False)
            summary = await enqueue_registered_live_batch(session, batch_id=bid)
            if kb_id is not None:
                await attach_batch_documents(session, kb_id, bid)
            managed = _managed_infrastructure_active()
            if summary.created:
                schema_ready = await vector_schema_ready(session)
                if not schema_ready and (model_config is not None or managed):
                    raise DirectoryError("MODEL_DISPATCH_MIGRATION_REQUIRED", 503)
                if schema_ready:
                    settings = get_settings()
                    if model_config is None:
                        model = await resolve_global_default_vlm(
                            session, settings, lock=True, legacy_if_unmigrated=True,
                            allow_parser_only=managed,
                        )
                        if model is not None:
                            model_config = caption_snapshot(model, settings)
                    else:
                        if await registry_ready(session):
                            await select_business(
                                session, settings, 'vlm_caption', model_config['provider'],
                                model_config['model'], lock=True, affected_operation='upload_caption',
                            )
                        # Even if Registry is missing, a pinned ID must fail closed.
                        # Legacy snapshots without an ID retain their original resolver.
                        await resolve_locked_model(
                            session, settings, model_config, 'vlm_caption',
                            lock=True, affected_operation='upload_caption',
                        )
                    if model_config is not None:
                        await write_caption_snapshots(session, summary.created_run_ids, model_config)
            if auto_index_upload is not None:
                if kb_id is not None and await embedding_schema_ready(session):
                    binding = await read_binding(session, kb_id)
                    if binding is not None:
                        await resolve_locked_model(
                            session, get_settings(), binding, 'embedding',
                            lock=True, affected_operation='auto_index',
                        )
                await record_auto_index_requests(session, kb_id, summary.run_ids)
    return {'batch_id': batch_id, 'status': 'queued',
            'processing_backend': 'p3_postgres_worker',
            'created': summary.created, 'already_queued_or_running': summary.already_queued_or_running,
            'already_completed': summary.already_completed}


async def schedule_uploaded_batch(settings, batch_id: str, *, model_config=None, kb_id=None) -> dict:
    """Chosen by an explicit API-process mode; NEVER dual-schedule one batch."""
    if get_execution_mode() == 'legacy':
        if model_config is not None or kb_id is not None:
            raise HTTPException(409, 'MODEL_SELECTION_REQUIRES_DURABLE_MODE')
        from app.api.batch_processing import enqueue_batch_processing
        return enqueue_batch_processing(settings, batch_id)
    try:
        if model_config is not None or kb_id is not None:
            return await _enqueue_durable(batch_id, model_config=model_config, kb_id=kb_id)
        return await _enqueue_durable(batch_id)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except Exception as exc:
        raise HTTPException(status_code=503, detail={
            'code': 'DURABLE_ENQUEUE_FAILED', 'batch_id': batch_id,
            'message': 'Saved files and DB registration remain for explicit retry; no old GPU task started.',
        }) from exc


async def schedule_auto_index_upload(settings, batch, *, kb_id: UUID, model_config) -> dict:
    if get_execution_mode() != "durable" or kb_id is None:
        raise HTTPException(409, "AUTO_INDEX_REQUIRES_DURABLE_KB_UPLOAD")
    try:
        registration = await run_in_threadpool(scan_saved_upload, batch, settings)
        return await _enqueue_durable(batch.batch_id, model_config=model_config, kb_id=kb_id,
                                      auto_index_upload=registration)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except Exception as exc:
        raise HTTPException(503, detail={
            "code": "AUTO_INDEX_ENQUEUE_FAILED", "batch_id": batch.batch_id,
            "message": "Upload was not accepted for automatic indexing.",
        }) from exc


async def schedule_batch_processing_request(settings, batch_id: str) -> dict:
    """POST /process: never send an already durable batch to the old scheduler."""
    existing = await get_durable_batch_status(batch_id)
    if existing is not None:
        raise HTTPException(status_code=409, detail={
            'code': 'P3_ALREADY_ENQUEUED', 'status': existing['status'],
            'message': 'Durable runs already exist. Workers retry automatically; no legacy reschedule.',
        })
    if get_execution_mode() == 'durable':
        # Reject old legacy batches; the new queue accepts only local_registered.
        try:
            return await _enqueue_durable(batch_id)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    from app.api.batch_processing import enqueue_batch_processing
    return enqueue_batch_processing(settings, batch_id)


async def reconcile_durable_counters_for_run(run_id: UUID) -> None:
    """Update summary counters after a Worker finishes, keep P2 provenance status.

    This operation is idempotent and optional for visibility: status API always
    calculates current counts from the ProcessingRun table directly.
    """
    db = get_database_manager()
    async with db.session_factory() as session:
        async with session.begin():
            run = await session.get(ProcessingRun, run_id)
            if run is None or run.pipeline_version not in LIVE_PIPELINE_VERSIONS:
                return
            candidates = (await session.execute(select(BatchDocument).where(
                BatchDocument.document_id == run.document_id
            ))).scalars().all()
            occurrences = [x for x in candidates if stable_live_run_id(x.batch_id, x.id) == run_id]
            if len(occurrences) != 1:
                raise RuntimeError('P3_COUNTER_RUN_UNMAPPED')
            batch = (await session.execute(select(UploadBatch).where(
                UploadBatch.id == occurrences[0].batch_id
            ).with_for_update())).scalar_one()
            snapshot = await _read_p3_batch(session, batch.id)
            if snapshot is None:
                raise RuntimeError('P3_COUNTER_BATCH_NOT_DURABLE')
            batch.completed_documents = snapshot['completed_documents']
            batch.failed_documents = snapshot['failed_documents']
            await session.flush()
