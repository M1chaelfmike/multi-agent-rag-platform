"""P3-01 durable PostgreSQL lease primitives (not wired to the old scheduler).

Every operation uses caller-owned AsyncSession and NEVER commits implicitly.
Caller must commit claim/heartbeat/status transition before taking external actions.
Old workers are fenced by the random lease_token; expired leases cannot complete.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import ProcessingRun


@dataclass(frozen=True)
class ClaimedRun:
    run_id: UUID
    document_id: UUID
    lease_token: UUID
    worker_id: str
    attempt_count: int
    lease_expires_at: datetime
    pipeline_version: str | None = None


def _validate(worker_id: str, lease_seconds: int) -> None:
    if not isinstance(worker_id, str) or not worker_id.strip() or len(worker_id) > 128:
        raise ValueError('worker_id must be a nonempty string up to 128 characters')
    if isinstance(lease_seconds, bool) or not isinstance(lease_seconds, int) or not 10 <= lease_seconds <= 3600:
        raise ValueError('lease_seconds must be an integer from 10 through 3600')


async def _server_now(s: AsyncSession) -> datetime:
    return (await s.execute(select(func.clock_timestamp()))).scalar_one()


async def claim_next_run(s: AsyncSession, *, worker_id: str, lease_seconds: int = 90) -> ClaimedRun | None:
    """Atomically claim one available queued run (SKIP LOCKED).

    Must be called in a new transaction; caller commits before doing work.
    Does NOT create new runs, adopt historical records or start MinerU.
    """
    _validate(worker_id, lease_seconds)
    now = await _server_now(s)
    stmt = (
        select(ProcessingRun)
        .where(
            ProcessingRun.status == 'queued',
            ProcessingRun.attempt_count < ProcessingRun.max_attempts,
            (ProcessingRun.next_retry_at.is_(None) | (ProcessingRun.next_retry_at <= now)),
        )
        .order_by(ProcessingRun.created_at, ProcessingRun.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    )
    run = (await s.execute(stmt)).scalar_one_or_none()
    if run is None:
        return None
    token = uuid4()
    run.status = 'running'
    run.worker_id = worker_id
    run.lease_token = token
    run.attempt_count += 1
    run.heartbeat_at = now
    run.lease_expires_at = now + timedelta(seconds=lease_seconds)
    run.next_retry_at = None
    run.started_at = run.started_at or now
    await s.flush()
    return ClaimedRun(run.id, run.document_id, token, worker_id, run.attempt_count, run.lease_expires_at)


async def _locked_owned_run(s: AsyncSession, run_id: UUID, worker_id: str, lease_token: UUID, now: datetime) -> ProcessingRun | None:
    if not isinstance(lease_token, UUID):
        raise ValueError('lease_token must be UUID')
    return (await s.execute(
        select(ProcessingRun).where(
            ProcessingRun.id == run_id,
            ProcessingRun.worker_id == worker_id,
            ProcessingRun.lease_token == lease_token,
            ProcessingRun.status == 'running',
            ProcessingRun.lease_expires_at > now,
        ).with_for_update()
    )).scalar_one_or_none()


async def heartbeat_run(s: AsyncSession, *, run_id: UUID, worker_id: str, lease_token: UUID, lease_seconds: int = 90) -> bool:
    """Only the current, non-expired owner may renew; old owners return False."""
    _validate(worker_id, lease_seconds)
    now = await _server_now(s)
    run = await _locked_owned_run(s, run_id, worker_id, lease_token, now)
    if run is None:
        return False
    run.heartbeat_at = now
    run.lease_expires_at = now + timedelta(seconds=lease_seconds)
    await s.flush()
    return True


async def finish_run(s: AsyncSession, *, run_id: UUID, worker_id: str, lease_token: UUID,
                     publication_verified: bool, quality_status: str) -> bool:
    """Finalize only AFTER P2 publication was confirmed by the caller.

    Never sets reuse_eligible; that decision belongs to the separate
    provenance/artifact verification workflow.
    """
    _validate(worker_id, 90)
    if not publication_verified:
        raise ValueError('Cannot finish processing before remote publication verification')
    if quality_status not in ('passed', 'needs_review'):
        raise ValueError('Invalid completed quality_status')
    now = await _server_now(s)
    run = await _locked_owned_run(s, run_id, worker_id, lease_token, now)
    if run is None:
        return False
    run.status = 'completed'
    run.quality_status = quality_status
    run.finished_at = now
    run.worker_id = None
    run.lease_token = None
    run.lease_expires_at = None
    run.next_retry_at = None
    run.reuse_eligible = False
    await s.flush()
    return True


async def fail_run(s: AsyncSession, *, run_id: UUID, worker_id: str, lease_token: UUID,
                   error_message: str, retry_delay_seconds: int = 30, retryable: bool = True) -> str:
    """Retry the SAME run up to max_attempts, otherwise mark failed."""
    _validate(worker_id, 90)
    if not 0 <= retry_delay_seconds <= 86400:
        raise ValueError('Invalid retry delay')
    now = await _server_now(s)
    run = await _locked_owned_run(s, run_id, worker_id, lease_token, now)
    if run is None:
        return 'NOT_OWNER'
    run.error_message = error_message[:4000]
    run.worker_id = None
    run.lease_token = None
    run.lease_expires_at = None
    if retryable and run.attempt_count < run.max_attempts:
        run.status = 'queued'
        run.next_retry_at = now + timedelta(seconds=retry_delay_seconds)
    else:
        run.status = 'failed'
        run.finished_at = now
        run.next_retry_at = None
    await s.flush()
    return run.status.upper()


async def recover_expired_runs(s: AsyncSession, *, batch_limit: int = 100,
                               retry_delay_seconds: int = 30) -> tuple[int, int]:
    """Recover stale running tasks; never touch unexpired leases or completed runs."""
    if not 1 <= batch_limit <= 500 or not 0 <= retry_delay_seconds <= 86400:
        raise ValueError('Invalid recovery parameters')
    now = await _server_now(s)
    runs = (await s.execute(
        select(ProcessingRun).where(
            ProcessingRun.status == 'running',
            ProcessingRun.lease_expires_at.is_not(None),
            ProcessingRun.lease_expires_at <= now,
        ).order_by(ProcessingRun.lease_expires_at, ProcessingRun.id)
        .limit(batch_limit).with_for_update(skip_locked=True)
    )).scalars().all()
    requeued = failed = 0
    for run in runs:
        run.worker_id = None
        run.lease_token = None
        run.lease_expires_at = None
        run.error_message = 'Worker lease expired; recovery required'
        if run.attempt_count < run.max_attempts:
            run.status = 'queued'
            run.next_retry_at = now + timedelta(seconds=retry_delay_seconds)
            requeued += 1
        else:
            run.status = 'failed'
            run.finished_at = now
            run.next_retry_at = None
            failed += 1
    await s.flush()
    return requeued, failed
