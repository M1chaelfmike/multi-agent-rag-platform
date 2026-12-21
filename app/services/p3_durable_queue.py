"""P3-02a: append-only, occurrence-scoped queued runs for *new* live uploads.

This module deliberately does not modify the legacy scheduler, run MinerU,
share results between uploads, or make any ProcessingRun reusable. The caller
owns the AsyncSession transaction and MUST commit before a worker may claim.

P2's published run IDs and fingerprints are reused *exactly*. Two occurrences
of the same PDF receive different processing runs while provenance is unpinned.
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.business import BatchDocument, Document, ProcessingRun, SourceFile, UploadBatch
from app.services.live_artifact_publication import UNPINNED_PREFIX, stable_live_run_id

PIPELINE_VERSION = 'p3-live-unpinned-v1'
RECAPTION_PIPELINE_VERSION = 'p3-live-recaption-v1'
LIVE_PIPELINE_VERSIONS = (PIPELINE_VERSION, RECAPTION_PIPELINE_VERSION)
_ALLOWED_EXISTING = frozenset(('queued', 'running', 'completed'))


@dataclass(frozen=True)
class EnqueueSummary:
    batch_id: UUID
    created: int
    already_queued_or_running: int
    already_completed: int
    run_ids: tuple[UUID, ...]
    created_run_ids: tuple[UUID, ...]


async def enqueue_registered_live_batch(session: AsyncSession, *, batch_id: UUID,
                                        pipeline_version: str = PIPELINE_VERSION,
                                        max_attempts: int | None = None) -> EnqueueSummary:
    """Idempotent, transactional queue for a *single* new live Batch.

    Guardrails:
    * never adopts legacy batches, or a batch without saved upload records;
    * never clobbers/changes a P2 completed run;
    * all saved upload occurrences get their own stable ID and sentinel;
    * rollback the caller's transaction on ANY conflict/error;
    * does not modify UploadBatch/BatchDocument statuses, which P2 currently
      checks for 'local_registered' when publishing artifacts.
    """
    if not isinstance(batch_id, UUID):
        raise ValueError('batch_id must be UUID')
    if pipeline_version not in LIVE_PIPELINE_VERSIONS:
        raise ValueError('P3_UNSUPPORTED_PIPELINE_VERSION')
    effective_max_attempts = (
        int(get_settings().WORKER_MAX_ATTEMPTS) if max_attempts is None else max_attempts
    )
    if isinstance(effective_max_attempts, bool) or not isinstance(effective_max_attempts, int) or not 1 <= effective_max_attempts <= 20:
        raise ValueError('P3_INVALID_MAX_ATTEMPTS')
    batch = (await session.execute(
        select(UploadBatch).where(UploadBatch.id == batch_id).with_for_update()
    )).scalar_one_or_none()
    if batch is None or batch.status != 'local_registered':
        raise ValueError('P3_QUEUE_REQUIRES_LIVE_REGISTERED_BATCH')
    occurrences = (await session.execute(
        select(BatchDocument).where(BatchDocument.batch_id == batch_id)
        .order_by(BatchDocument.position, BatchDocument.id)
    )).scalars().all()
    if not occurrences or len(occurrences) != batch.total_documents:
        raise ValueError('P3_QUEUE_INCOMPLETE_UPLOAD_RECORDS')
    if [o.position for o in occurrences] != list(range(len(occurrences))):
        raise ValueError('P3_QUEUE_INVALID_UPLOAD_POSITIONS')

    created = running = completed = 0
    ids: list[UUID] = []
    created_ids: list[UUID] = []
    for occurrence in occurrences:
        if occurrence.status != 'local_registered':
            raise ValueError('P3_QUEUE_UNSUPPORTED_OCCURRENCE_STATUS')
        # Enforce FK relationships rather than trusting the occurrence payload.
        doc = await session.get(Document, occurrence.document_id)
        if doc is None or await session.get(SourceFile, doc.source_file_id) is None:
            raise ValueError('P3_QUEUE_SOURCE_DOCUMENT_MISSING')
        run_id = stable_live_run_id(batch_id, occurrence.id)
        sentinel = UNPINNED_PREFIX + occurrence.id.hex
        result = await session.execute(
            pg_insert(ProcessingRun).values(
                id=run_id, document_id=doc.id,
                processing_fingerprint=sentinel, pipeline_version=pipeline_version,
                status='queued', reuse_eligible=False,
                attempt_count=0, max_attempts=effective_max_attempts,
            ).on_conflict_do_nothing(index_elements=['id'])
        )
        row = (await session.execute(
            select(ProcessingRun).where(ProcessingRun.id == run_id).with_for_update()
        )).scalar_one()
        if (row.document_id != doc.id or row.processing_fingerprint != sentinel or
                row.reuse_eligible or row.status not in _ALLOWED_EXISTING or
                row.pipeline_version != pipeline_version):
            # A P2-completed run predating queue can have the P2 legacy
            # pipeline_version label. Accept that only for completed runs.
            if not (pipeline_version == PIPELINE_VERSION and row.document_id == doc.id and row.processing_fingerprint == sentinel and
                    row.status == 'completed' and not row.reuse_eligible and
                    row.pipeline_version.startswith('live-processor-')):
                raise ValueError('P3_QUEUE_RUN_ID_CONFLICT')
        if result.rowcount == 1:
            created += 1
            created_ids.append(run_id)
        elif row.status == 'completed':
            completed += 1
        else:
            running += 1
        ids.append(run_id)
    await session.flush()
    return EnqueueSummary(batch_id, created, running, completed, tuple(ids), tuple(created_ids))
