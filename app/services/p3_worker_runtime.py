"""P3-02b standalone lease-fenced Worker engine, NOT activated by import.

The old /documents/upload scheduler is left unchanged in this increment.
A future P3-02c release must explicitly wire P3 enqueue and disable legacy
in-process recovery *before* starting any worker in a live environment.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import ProcessingRun
from app.services.live_artifact_publication import UNPINNED_PREFIX
from app.services.p3_durable_queue import LIVE_PIPELINE_VERSIONS, PIPELINE_VERSION, RECAPTION_PIPELINE_VERSION
from app.services.model_dispatch import read_caption_snapshot
from app.services.model_directory import resolve_locked_model
from app.services.model_registry import ModelError, caption_settings
from app.services.p3_fenced_publication import (
    LeaseLost, publish_claimed_document, resolve_claim_occurrence, validate_owner,
)
from app.services.processing_job_lease import (
    ClaimedRun, fail_run, heartbeat_run,
)


@dataclass(frozen=True)
class WorkerResult:
    status: str
    run_id: str | None
    details: str = ''


def processing_retryable(error: Exception) -> bool:
    if isinstance(error, ModelError) or str(error) in {
        "RECAPTION_MODEL_SNAPSHOT_MISSING", "RECAPTION_SOURCE_CHECKPOINT_INVALID",
        "P3_FINGERPRINT_MISMATCH", "P3_RUN_UNMAPPED_OR_AMBIGUOUS",
    }:
        return False
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in {408, 409, 425, 429} or error.response.status_code >= 500
    return True


async def claim_next_live_run(session: AsyncSession, *, worker_id: str,
                              lease_seconds: int = 90, parser_only: bool = False, settings=None) -> ClaimedRun | None:
    """Claim P3 LIVE runs only; never take unrelated/legacy queued runs."""
    if (not isinstance(worker_id, str) or not worker_id.strip() or
            len(worker_id) > 128 or isinstance(lease_seconds, bool) or
            not isinstance(lease_seconds, int) or not 30 <= lease_seconds <= 3600):
        raise ValueError('Invalid live worker identity / lease seconds')
    now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    query = select(ProcessingRun).where(
        ProcessingRun.status == 'queued',
        ProcessingRun.pipeline_version.in_(LIVE_PIPELINE_VERSIONS),
        ProcessingRun.processing_fingerprint.startswith(UNPINNED_PREFIX),
        ProcessingRun.attempt_count < ProcessingRun.max_attempts,
        (ProcessingRun.next_retry_at.is_(None) | (ProcessingRun.next_retry_at <= now)),
    )
    if parser_only:
        query = query.where(ProcessingRun.pipeline_version == PIPELINE_VERSION, text(
            "NOT EXISTS (SELECT 1 FROM processing_run_model_configs c WHERE c.run_id=processing_runs.id)"))
    query = query.order_by(ProcessingRun.created_at, ProcessingRun.id).with_for_update(skip_locked=True)
    if getattr(settings, "_managed_provider_revisions", None) is None:
        run = (await session.execute(query.limit(1))).scalar_one_or_none()
    else:
        run = await _eligible_managed_run(session, query, settings)
    if run is None:
        return None
    if getattr(settings, "_managed_provider_revisions", None) is not None:
        # Provider diagnostics can take seconds. Start the lease after admission.
        now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    token = uuid4()
    run.worker_id = worker_id
    run.lease_token = token
    run.status = 'running'
    run.heartbeat_at = now
    run.lease_expires_at = now + timedelta(seconds=lease_seconds)
    run.attempt_count += 1
    run.next_retry_at = None
    run.started_at = run.started_at or now
    await session.flush()
    return ClaimedRun(run.id, run.document_id, token, worker_id,
                      run.attempt_count, run.lease_expires_at, run.pipeline_version)


async def _eligible_managed_run(session, query, settings):
    from app.services.provider_configuration import provider_reachable

    checked = {}
    refused = []
    while True:
        candidates = (await session.scalars(query.where(ProcessingRun.id.not_in(refused)).limit(32))).all()
        if not candidates:
            return None
        for run in candidates:
            snapshot = await read_caption_snapshot(session, run.id)
            if snapshot is None and run.pipeline_version == PIPELINE_VERSION:
                return run
            if snapshot is not None:
                try:
                    model = await resolve_locked_model(session, settings, snapshot, "vlm_caption")
                except ModelError:
                    pass
                else:
                    if await provider_reachable(model, checked):
                        return run
            refused.append(run.id)


async def recover_expired_live_runs(session: AsyncSession, *, limit: int = 100,
                                    retry_seconds: int = 60) -> tuple[int, int]:
    """Recover P3 runs only, never legacy or another worker implementation."""
    if not 1 <= limit <= 500 or not 0 <= retry_seconds <= 86400:
        raise ValueError('Invalid recovery arguments')
    now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    rows = (await session.execute(select(ProcessingRun).where(
        ProcessingRun.status == 'running',
        ProcessingRun.pipeline_version.in_(LIVE_PIPELINE_VERSIONS),
        ProcessingRun.lease_expires_at.is_not(None),
        ProcessingRun.lease_expires_at <= now,
    ).order_by(ProcessingRun.lease_expires_at, ProcessingRun.id)
        .limit(limit).with_for_update(skip_locked=True))).scalars().all()
    queued = failed = 0
    for run in rows:
        run.lease_token = None
        run.worker_id = None
        run.lease_expires_at = None
        run.error_message = 'P3 Worker heartbeat expired; retry pending'
        if run.attempt_count < run.max_attempts:
            run.status = 'queued'
            run.next_retry_at = now + timedelta(seconds=retry_seconds)
            queued += 1
        else:
            run.status = 'failed'
            run.finished_at = now
            run.next_retry_at = None
            failed += 1
    await session.flush()
    return queued, failed


def resolve_heartbeat_interval(
    *,
    lease_seconds: int,
    heartbeat_interval_seconds: float | None = None,
    settings=None,
) -> float:
    """Resolve heartbeat cadence using the same bound as deployment config."""
    if heartbeat_interval_seconds is not None:
        if isinstance(heartbeat_interval_seconds, bool) or not isinstance(heartbeat_interval_seconds, (int, float)):
            raise ValueError('Invalid heartbeat_interval_seconds')
        interval = float(heartbeat_interval_seconds)
        if not 0.0 < interval <= lease_seconds / 2:
            raise ValueError('heartbeat_interval_seconds must be positive and at most half of lease_seconds')
        return interval
    default_interval = lease_seconds / 3.0
    if settings is None:
        return default_interval
    configured_lease = int(getattr(settings, 'WORKER_LEASE_SECONDS', 90))
    configured_hb = float(getattr(settings, 'WORKER_HEARTBEAT_INTERVAL_SECONDS', default_interval))
    interval = min(configured_hb, default_interval) if lease_seconds != configured_lease else configured_hb
    if not 0.0 < interval <= lease_seconds / 2:
        raise ValueError('WORKER_HEARTBEAT_INTERVAL_SECONDS must be positive and at most half of lease_seconds')
    return interval


async def _heartbeat(db, claim: ClaimedRun, *, lease_seconds: int,
                     stop: asyncio.Event, lost: asyncio.Event,
                     heartbeat_interval_seconds: float | None = None) -> None:
    """Separate short-lived SQL sessions; never share Worker transaction."""
    interval = resolve_heartbeat_interval(
        lease_seconds=lease_seconds,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
    )
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval)
            break
        except asyncio.TimeoutError:
            pass
        try:
            async with db.session_factory() as session:
                async with session.begin():
                    renewed = await heartbeat_run(
                        session, run_id=claim.run_id, worker_id=claim.worker_id,
                        lease_token=claim.lease_token, lease_seconds=lease_seconds)
            if not renewed:
                lost.set()
                return
        except Exception:
            # Fail closed: DB outage means a lease cannot be proven current.
            lost.set()
            return


async def execute_claimed_run(*, db, settings, claim: ClaimedRun,
                              lease_seconds: int = 90,
                              heartbeat_interval_seconds: float | None = None,
                              retry_delay_seconds: int | None = None,
                              root: Path | None = None,
                              pipeline_runner=None, publisher=None) -> WorkerResult:
    """Drive one *already claimed and committed* P3 run.

    The pipeline is resumable at its existing stage boundaries. An already
    completed local `pipeline_state.json` skips expensive reprocessing and
    retries only publication. Published Run finalization is fenced by the DB.
    The caller must not enqueue the same Batch in the old in-process scheduler.
    """
    if root is None:
        root = Path(__file__).resolve().parents[2]
    effective_heartbeat = resolve_heartbeat_interval(
        lease_seconds=lease_seconds,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
        settings=settings,
    )
    effective_retry_delay = (
        int(getattr(settings, 'WORKER_RETRY_DELAY_SECONDS', 60))
        if retry_delay_seconds is None
        else int(retry_delay_seconds)
    )
    uses_default_pipeline = pipeline_runner is None
    if uses_default_pipeline:
        from app.services.document_pipeline_service import run_document_pipeline
        pipeline_runner = run_document_pipeline
    if publisher is None:
        publisher = publish_claimed_document
    stop, lost = asyncio.Event(), asyncio.Event()
    heartbeat = asyncio.create_task(
        _heartbeat(
            db, claim, lease_seconds=lease_seconds, stop=stop, lost=lost,
            heartbeat_interval_seconds=effective_heartbeat,
        ),
        name='p3-heartbeat',
    )
    try:
        async with db.session_factory() as session:
            bid, local_id = await resolve_claim_occurrence(session, claim)
            snapshot = await read_caption_snapshot(session, claim.run_id) if uses_default_pipeline else None
        if (uses_default_pipeline and claim.pipeline_version == RECAPTION_PIPELINE_VERSION
                and not (snapshot or {}).get("regenerated_from_run_id")):
            raise ValueError("RECAPTION_MODEL_SNAPSHOT_MISSING")
        status_path = settings.output_dir / bid.hex / local_id.hex / 'pipeline_state.json'
        state = None
        if status_path.is_file() and not status_path.is_symlink():
            try:
                state = json.loads(status_path.read_text(encoding='utf-8-sig'))
            except (ValueError, OSError):
                state = None
        completed = (isinstance(state, dict) and state.get('status') == 'completed' and
                     state.get('batch_id') == bid.hex and state.get('document_id') == local_id.hex)
        if not completed:
            run_settings = settings
            before_vlm_caption = None
            if snapshot:
                op = "recaption" if snapshot.get("regenerated_from_run_id") else "upload_caption"
                async with db.session_factory() as session:
                    model = await resolve_locked_model(
                        session, settings, snapshot, 'vlm_caption', affected_operation=op,
                    )
                run_settings = caption_settings(settings, snapshot, model=model)

                async def _recheck_vlm_before_caption():
                    from app.core.config import get_settings

                    effective = get_settings() if model.provider_revision is not None else settings
                    async with db.session_factory() as check_session:
                        current = await resolve_locked_model(
                            check_session, effective, snapshot, 'vlm_caption', affected_operation=op,
                        )
                    return caption_settings(effective, snapshot, model=current)

                before_vlm_caption = _recheck_vlm_before_caption
            if uses_default_pipeline and before_vlm_caption is not None:
                await pipeline_runner(
                    settings=run_settings,
                    batch_id=bid.hex,
                    document_id=local_id.hex,
                    before_vlm_caption=before_vlm_caption,
                )
            else:
                await pipeline_runner(settings=run_settings, batch_id=bid.hex, document_id=local_id.hex)
        if lost.is_set():
            raise LeaseLost('P3_HEARTBEAT_LOST')
        async with db.session_factory() as session:
            await validate_owner(session, claim)
        info = await publisher(claim=claim, settings=settings, manager=db, root=root)
        if info.get('reuse_eligible') is not False:
            raise ValueError('P3_PUBLISHER_MUST_NOT_ENABLE_REUSE')
        return WorkerResult('COMPLETED', str(claim.run_id), str(info.get('db_rows_added')))
    except asyncio.CancelledError:
        # Let the lease expire; task must never be marked successful on cancel.
        raise
    except LeaseLost as exc:
        return WorkerResult('LEASE_LOST', str(claim.run_id), str(exc))
    except Exception as exc:
        async with db.session_factory() as session:
            async with session.begin():
                status = await fail_run(
                    session, run_id=claim.run_id, worker_id=claim.worker_id,
                    lease_token=claim.lease_token,
                    error_message=f'{type(exc).__name__}: {exc}',
                    retry_delay_seconds=effective_retry_delay, retryable=processing_retryable(exc))
        return WorkerResult(status, str(claim.run_id), type(exc).__name__)
    finally:
        stop.set()
        await heartbeat


async def worker_once(*, db, settings, worker_id: str, lease_seconds: int | None = None,
                      heartbeat_interval_seconds: float | None = None,
                      retry_delay_seconds: int | None = None,
                      recovery_batch_limit: int | None = None,
                      root: Path | None = None, pipeline_runner=None,
                      publisher=None, parser_only=False) -> WorkerResult:
    """One-shot worker loop step. Does not activate itself on application startup."""
    effective_lease = (
        int(getattr(settings, 'WORKER_LEASE_SECONDS', 90))
        if lease_seconds is None
        else int(lease_seconds)
    )
    effective_retry_delay = (
        int(getattr(settings, 'WORKER_RETRY_DELAY_SECONDS', 60))
        if retry_delay_seconds is None
        else int(retry_delay_seconds)
    )
    effective_recovery_limit = (
        int(getattr(settings, 'WORKER_RECOVERY_BATCH_LIMIT', 100))
        if recovery_batch_limit is None
        else int(recovery_batch_limit)
    )
    effective_heartbeat = resolve_heartbeat_interval(
        lease_seconds=effective_lease,
        heartbeat_interval_seconds=heartbeat_interval_seconds,
        settings=settings,
    )
    await db.probe()
    async with db.session_factory() as session:
        async with session.begin():
            await recover_expired_live_runs(
                session, limit=effective_recovery_limit, retry_seconds=effective_retry_delay,
            )
    async with db.session_factory() as session:
        async with session.begin():
            claim = await claim_next_live_run(session, worker_id=worker_id,
                                             lease_seconds=effective_lease, parser_only=parser_only, settings=settings)
    if claim is None:
        return WorkerResult('NO_JOBS', None)
    return await execute_claimed_run(
        db=db, settings=settings, claim=claim, lease_seconds=effective_lease,
        heartbeat_interval_seconds=effective_heartbeat,
        retry_delay_seconds=effective_retry_delay,
        root=root, pipeline_runner=pipeline_runner, publisher=publisher)
