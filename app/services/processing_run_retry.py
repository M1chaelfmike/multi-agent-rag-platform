"""Requeue a failed live run without restarting or bypassing its Worker.

Lock order matches enqueue: Batch, then Run. Successful manual retry requests
are retained in processing_stage_runs, including the preceding failure.
"""
import asyncio
import hashlib
import json
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.models.business import (
    BatchDocument, Document, DocumentArtifact, ProcessingRun, ProcessingStageRun, SourceFile, UploadBatch,
)
from app.services.live_artifact_publication import UNPINNED_PREFIX, stable_live_run_id
from app.services.model_dispatch import read_caption_snapshot
from app.services.model_directory import resolve_locked_model
from app.services.p3_durable_queue import LIVE_PIPELINE_VERSIONS
from app.services.p3_execution_switch import _read_p3_batch


def _conflict(code: str) -> None:
    raise HTTPException(status_code=409, detail={"code": code})


def _check_local_upload(settings: Settings, batch_id: UUID, local_id: UUID,
                        expected_sha256: str, expected_size: int) -> None:
    """Fail before allocating an attempt when the original input is unavailable."""
    manifest = settings.task_dir / f"{batch_id.hex}.json"
    pdf = settings.upload_dir / batch_id.hex / f"{local_id.hex}.pdf"
    for path, root in ((manifest, settings.task_dir), (pdf, settings.upload_dir)):
        if (path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(root.resolve())):
            _conflict("RETRY_INPUT_UNAVAILABLE")
    try:
        metadata = json.loads(manifest.read_text(encoding="utf-8-sig"))
        valid = (isinstance(metadata, dict) and metadata.get("batch_id") == batch_id.hex
                 and any(isinstance(doc, dict) and doc.get("document_id") == local_id.hex
                         for doc in metadata.get("documents", [])))
    except (OSError, ValueError, TypeError):
        valid = False
    if not valid:
        _conflict("RETRY_UPLOAD_METADATA_INVALID")
    digest = hashlib.sha256()
    with pdf.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    if pdf.stat().st_size != expected_size or digest.hexdigest() != expected_sha256:
        _conflict("RETRY_INPUT_CHECKSUM_MISMATCH")


async def retry_processing_run(session: AsyncSession, *, run_id: UUID,
                               settings: Settings, reason: str) -> dict:
    """Caller owns the transaction. No file/model/MinIO mutations occur here."""
    initial = await session.get(ProcessingRun, run_id)
    if initial is None:
        raise HTTPException(status_code=404, detail="Processing run not found")
    if initial.pipeline_version not in LIVE_PIPELINE_VERSIONS:
        _conflict("RETRY_REQUIRES_DURABLE_RUN")
    candidates = (await session.execute(select(BatchDocument).where(
        BatchDocument.document_id == initial.document_id,
    ))).scalars().all()
    matches = [row for row in candidates
               if stable_live_run_id(row.batch_id, row.id) == run_id]
    if len(matches) != 1:
        _conflict("RETRY_RUN_OCCURRENCE_INVALID")
    occurrence = matches[0]
    batch = (await session.execute(select(UploadBatch).where(
        UploadBatch.id == occurrence.batch_id,
    ).with_for_update())).scalar_one()
    run = (await session.execute(select(ProcessingRun).where(
        ProcessingRun.id == run_id,
    ).with_for_update().execution_options(populate_existing=True))).scalar_one()
    if (batch.status != "local_registered" or occurrence.status != "local_registered"
            or run.pipeline_version not in LIVE_PIPELINE_VERSIONS or run.reuse_eligible
            or run.document_id != occurrence.document_id
            or run.processing_fingerprint != UNPINNED_PREFIX + occurrence.id.hex):
        _conflict("RETRY_RUN_PROVENANCE_INVALID")

    def response(already_queued: bool) -> dict:
        return {"run_id": run.id, "batch_id": batch.id.hex,
                "document_id": occurrence.id.hex, "status": "queued",
                "processing_backend": "p3_postgres_worker",
                "attempt_count": run.attempt_count, "max_attempts": run.max_attempts,
                "already_queued": already_queued, "resume_strategy": "checkpoint"}

    # A double click while queued is harmless and grants no extra attempts.
    if run.status == "queued":
        return response(True)
    if run.status not in {"failed", "interrupted"}:
        _conflict("RETRY_REQUIRES_FAILED_OR_INTERRUPTED_RUN")
    if (await session.execute(select(DocumentArtifact.id).where(
        DocumentArtifact.processing_run_id == run_id,
    ).limit(1))).scalar_one_or_none() is not None:
        _conflict("RETRY_RUN_ALREADY_HAS_PUBLISHED_ARTIFACTS")
    caption_snapshot = await read_caption_snapshot(session, run_id)
    if caption_snapshot is not None:
        op = "recaption" if caption_snapshot.get("regenerated_from_run_id") else "upload_caption"
        await resolve_locked_model(session, settings, caption_snapshot, "vlm_caption", lock=True, affected_operation=op)
    source = (await session.execute(select(SourceFile).join(
        Document, Document.source_file_id == SourceFile.id,
    ).where(Document.id == run.document_id))).scalar_one()
    await asyncio.to_thread(_check_local_upload, settings, batch.id, occurrence.id,
                            source.sha256, source.size_bytes)
    now = (await session.execute(select(func.clock_timestamp()))).scalar_one()
    retry_number = (await session.execute(select(func.coalesce(
        func.max(ProcessingStageRun.attempt), 0,
    )).where(ProcessingStageRun.processing_run_id == run.id,
             ProcessingStageRun.stage_name == "manual_retry"))).scalar_one() + 1
    session.add(ProcessingStageRun(
        processing_run_id=run.id, stage_name="manual_retry",
        attempt=retry_number, status="completed", started_at=now, finished_at=now,
        error_message=json.dumps({"reason": reason, "previous_status": run.status,
                                  "previous_error": run.error_message,
                                  "previous_finished_at": str(run.finished_at) if run.finished_at else None,
                                  "attempt_count": run.attempt_count,
                                  "previous_max_attempts": run.max_attempts}, ensure_ascii=False),
    ))
    # Preserve the cumulative count; an exhausted run receives one new attempt.
    run.max_attempts = max(run.max_attempts, run.attempt_count + 1)
    run.status = "queued"
    run.error_message = None
    run.quality_status = None
    run.worker_id = run.lease_token = run.lease_expires_at = run.heartbeat_at = None
    run.next_retry_at = now
    run.finished_at = None
    run.reuse_eligible = False
    await session.flush()
    snapshot = await _read_p3_batch(session, batch.id)
    if snapshot is None:
        _conflict("RETRY_BATCH_STATUS_UNAVAILABLE")
    batch.completed_documents = snapshot["completed_documents"]
    batch.failed_documents = snapshot["failed_documents"]
    await session.flush()
    return response(False)
