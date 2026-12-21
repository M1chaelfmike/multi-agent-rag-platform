"""P3 targeted exhausted-run recovery; read-only unless --apply explicitly given.

Safely allow exactly one additional attempt of one exhausted P3 live run.
Do not run while another Worker instance is still processing that run.
No tables, other runs, MinIO objects, source documents or upload batches are changed.
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import os
import sys
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def eligible_for_single_retry(*, status: str, attempt_count: int, max_attempts: int,
                              lease_expires_at: datetime | None, now: datetime) -> str:
    """Return a reason instead of changing anything on an unsafe state."""
    if status not in ('running', 'failed'):
        return 'NOT_FAILED_OR_EXPIRED_RUNNING'
    if attempt_count < 1 or max_attempts < 1 or attempt_count != max_attempts:
        return 'NOT_EXHAUSTED_AT_MAX_ATTEMPTS'
    if status == 'running':
        if lease_expires_at is None:
            return 'RUNNING_WITHOUT_EXPIRY_MANUAL_REVIEW'
        if lease_expires_at > now:
            return 'RUNNING_LEASE_STILL_VALID'
    return 'ELIGIBLE'


async def _related_occurrence(session, run):
    from sqlalchemy import select
    from app.models.business import BatchDocument, UploadBatch
    from app.services.live_artifact_publication import stable_live_run_id

    candidates = (await session.execute(
        select(BatchDocument, UploadBatch)
        .join(UploadBatch, UploadBatch.id == BatchDocument.batch_id)
        .where(BatchDocument.document_id == run.document_id)
    )).all()
    matches = [(occ, batch) for occ, batch in candidates
               if stable_live_run_id(occ.batch_id, occ.id) == run.id]
    if len(matches) != 1:
        raise RuntimeError(f'RUN_OCCURRENCE_MAPPING_INVALID match_count={len(matches)}')
    occ, batch = matches[0]
    if (batch.status != 'local_registered' or occ.status != 'local_registered'):
        raise RuntimeError('RUN_SOURCE_PROVENANCE_NOT_LOCAL_REGISTERED')
    return occ, batch


async def _inspect_batch(session, batch_id: UUID) -> None:
    from sqlalchemy import select
    from app.models.business import BatchDocument, UploadBatch, ProcessingRun
    from app.services.live_artifact_publication import stable_live_run_id

    batch = await session.get(UploadBatch, batch_id)
    if batch is None:
        print(f'BATCH_NOT_FOUND={batch_id}')
        return
    print(f'BATCH id={batch.id} source_status={batch.status} total_documents={batch.total_documents}')
    occs = (await session.execute(
        select(BatchDocument).where(BatchDocument.batch_id == batch_id)
        .order_by(BatchDocument.position)
    )).scalars().all()
    for occ in occs:
        rid = stable_live_run_id(occ.batch_id, occ.id)
        run = await session.get(ProcessingRun, rid)
        if run is None:
            print(f'BATCH_ITEM position={occ.position} upload_id={occ.id} filename={occ.original_filename!r} run_id={rid} status=NO_RUN')
        else:
            print(f'BATCH_ITEM position={occ.position} upload_id={occ.id} filename={occ.original_filename!r} run_id={rid} status={run.status} attempts={run.attempt_count}/{run.max_attempts}')


async def _run(args) -> int:
    from sqlalchemy import func, select, text
    from app.db.session import get_database_manager
    from app.models.business import DocumentArtifact, ProcessingRun
    from app.services.p3_durable_queue import PIPELINE_VERSION
    from app.services.p3_execution_switch import get_execution_mode
    from app.services.live_artifact_publication import UNPINNED_PREFIX
    from app.services.p3_schema_compatibility import require_lease_schema

    db = get_database_manager()
    try:
        ident = await db.probe()
        print('DB_IDENTITY database=' + ident['database'] + ' role=' + ident['role'])
        async with db.session_factory() as session:
            await require_lease_schema(session)
        if args.apply:
            if not args.worker_stopped:
                raise RuntimeError('APPLY_REQUIRES_--worker-stopped')
            if get_execution_mode() != 'durable':
                raise RuntimeError('APPLY_REQUIRES_CDP_P3_EXECUTION_MODE=durable')
            if args.expected_attempts is None or args.expected_max_attempts is None:
                raise RuntimeError('APPLY_REQUIRES_--expected-attempts_AND_--expected-max-attempts')

        async with db.session_factory() as session:
            async with session.begin():
                now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
                query = select(ProcessingRun).where(ProcessingRun.id == args.run_id)
                if args.apply:
                    query = query.with_for_update()
                run = (await session.execute(query)).scalar_one_or_none()
                if run is None:
                    raise RuntimeError('RUN_NOT_FOUND')
                if run.pipeline_version != PIPELINE_VERSION or not run.processing_fingerprint.startswith(UNPINNED_PREFIX):
                    raise RuntimeError('REFUSE_NON_P3_LIVE_RUN')
                occ, batch = await _related_occurrence(session, run)
                rows = (await session.execute(
                    select(func.count()).select_from(DocumentArtifact)
                    .where(DocumentArtifact.processing_run_id == run.id)
                )).scalar_one()
                reason = eligible_for_single_retry(
                    status=run.status, attempt_count=run.attempt_count,
                    max_attempts=run.max_attempts, lease_expires_at=run.lease_expires_at, now=now)
                print(f'RUN id={run.id} batch={batch.id} occurrence={occ.id}')
                if args.batch_id is not None:
                    print('RUN_MATCHES_SUPPLIED_BATCH=' + str(batch.id == args.batch_id).lower())
                    if args.apply and batch.id != args.batch_id:
                        raise RuntimeError('REFUSE_SUPPLIED_BATCH_NOT_THIS_RUN')
                print(f'RUN_STATE status={run.status} attempts={run.attempt_count}/{run.max_attempts} expires={run.lease_expires_at} db_now={now} artifacts={rows}')
                print(f'RETRY_ELIGIBILITY={reason}')
                if args.apply:
                    if reason != 'ELIGIBLE':
                        raise RuntimeError('REFUSE_RETRY_' + reason)
                    if rows:
                        raise RuntimeError(f'REFUSE_ALREADY_REGISTERED_ARTIFACTS count={rows}')
                    if args.expected_attempts != run.attempt_count or args.expected_max_attempts != run.max_attempts:
                        raise RuntimeError('REFUSE_CHANGED_ATTEMPT_COUNTERS')
                    previous = (run.error_message or '').strip()[:1600]
                    run.status = 'queued'
                    # Keep attempt_count unchanged. Next claim increments it to 4.
                    run.max_attempts += 1
                    run.worker_id = None
                    run.lease_token = None
                    run.lease_expires_at = None
                    run.heartbeat_at = None
                    run.next_retry_at = now
                    run.finished_at = None
                    run.reuse_eligible = False
                    run.error_message = ('Operator-authorized single retry after VLM configuration change; '
                                         'previous_error=' + previous)[:4000]
                    await session.flush()
            if args.apply:
                print(f'RETRY_COMMITTED=true run_id={run.id} status=queued attempts={run.attempt_count}/{run.max_attempts}')
            else:
                print('DRY_RUN=true no changes')
            if args.batch_id is not None:
                await _inspect_batch(session, args.batch_id)
        return 0
    finally:
        await db.dispose()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', type=UUID, required=True)
    p.add_argument('--batch-id', type=UUID, help='Optional separate batch to inspect; not modified')
    p.add_argument('--apply', action='store_true', help='Allow one additional attempt for this specific run')
    p.add_argument('--worker-stopped', action='store_true', help='Explicit acknowledgement: Worker process has stopped')
    p.add_argument('--expected-attempts', type=int)
    p.add_argument('--expected-max-attempts', type=int)
    args = p.parse_args()
    try:
        return asyncio.run(_run(args))
    except Exception as exc:
        print('RETRY_REFUSED=' + str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
