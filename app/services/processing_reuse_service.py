"""P1-06: read-only reuse planner and optional concurrency-safe run reservation.

No execution shortcut is enabled here. P2 must publish/check all required
MinIO artifacts; P3 must own the durable worker lifecycle. Never promote
legacy local pipeline states to 'reusable' from existence alone.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from uuid import UUID, uuid4

from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.business import Document, DocumentArtifact, ProcessingRun, SourceFile
from app.services.processing_fingerprint import ProcessingFingerprint

# P2 must publish a *sealed* artifact_manifest that inventories and verifies
# every image reference and output object, as well as registering these types.
# Having one local final.md does not satisfy this checklist.
REQUIRED_REUSE_ARTIFACT_TYPES = frozenset({
    "result_zip", "result_manifest", "content_list_v2", "middle_json",
    "caption_manifest", "final_markdown", "quality_report", "artifact_manifest",
})
_ACTIVE = ("queued", "running")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ReuseDecision:
    status: str
    message: str
    run_id: UUID | None = None
    missing_artifact_types: tuple[str, ...] = ()

    def summary(self) -> dict:
        return {
            "status": self.status, "message": self.message,
            "run_id": str(self.run_id) if self.run_id else None,
            "missing_artifacts": list(self.missing_artifact_types),
        }


async def decide_processing_reuse(
    session: AsyncSession,
    *, document_id: UUID,
    fingerprint: ProcessingFingerprint,
    allow_needs_review: bool = False,
) -> ReuseDecision:
    """Fail closed when provenance, source storage or artifacts aren't verified.

    Caller must verify that document_id is the canonical Documents.id; the
    old upload-local document ID is a different BatchDocument.id.
    """
    if not fingerprint.complete:
        return ReuseDecision("PROVENANCE_INCOMPLETE", "Processing recipe lacks pinned provenance")
    if not _SHA256.fullmatch(fingerprint.value):
        raise ValueError("Invalid processing fingerprint")

    source = (await session.execute(
        select(SourceFile)
        .join(Document, Document.source_file_id == SourceFile.id)
        .where(Document.id == document_id)
    )).scalar_one_or_none()
    if source is None:
        return ReuseDecision("DOCUMENT_NOT_FOUND", "Canonical document not found")

    active = (await session.execute(
        select(ProcessingRun).where(
            ProcessingRun.document_id == document_id,
            ProcessingRun.processing_fingerprint == fingerprint.value,
            ProcessingRun.status.in_(_ACTIVE),
        ).order_by(ProcessingRun.created_at.desc()).limit(1)
    )).scalar_one_or_none()
    if active is not None:
        return ReuseDecision("ALREADY_ACTIVE", "Existing queued or running processing task", active.id)

    completed = (await session.execute(
        select(ProcessingRun).where(
            ProcessingRun.document_id == document_id,
            ProcessingRun.processing_fingerprint == fingerprint.value,
            ProcessingRun.status == "completed",
            ProcessingRun.reuse_eligible.is_(True),
        ).order_by(ProcessingRun.finished_at.desc().nullslast(), ProcessingRun.created_at.desc())
    )).scalars().all()
    if not completed:
        return ReuseDecision("NEEDS_PROCESSING", "No completed, explicitly eligible processing run")

    incomplete_artifacts: set[str] = set()
    awaiting_review = False
    for run in completed:
        if run.quality_status not in ("passed", "needs_review"):
            continue
        if source.storage_status != "available" or not source.bucket or not source.object_key:
            return ReuseDecision("AWAITING_STORAGE", "Original PDF has not been verified in MinIO", run.id)

        artifacts = (await session.execute(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == document_id,
                DocumentArtifact.processing_run_id == run.id,
            )
        )).scalars().all()
        verified = {
            a.artifact_type for a in artifacts
            if a.status == "available" and a.verified_at is not None
            and a.sha256 and _SHA256.fullmatch(a.sha256)
            and a.bucket and a.object_key and a.size_bytes >= 0
        }
        missing = REQUIRED_REUSE_ARTIFACT_TYPES - verified
        if missing:
            incomplete_artifacts.update(missing)
            continue
        if run.quality_status == "needs_review" and not allow_needs_review:
            awaiting_review = True
            continue
        return ReuseDecision("REUSABLE", "Verified artifact metadata permits reuse", run.id)

    if incomplete_artifacts:
        return ReuseDecision(
            "AWAITING_ARTIFACTS",
            "Completed runs lack required verified MinIO artifacts",
            missing_artifact_types=tuple(sorted(incomplete_artifacts)),
        )
    if awaiting_review:
        return ReuseDecision("REVIEW_REQUIRED", "Caption quality requires explicit review policy")
    return ReuseDecision("NEEDS_PROCESSING", "No completed run satisfies quality policy")


async def reserve_processing_run(
    session: AsyncSession, *, document_id: UUID,
    fingerprint: ProcessingFingerprint, pipeline_version: str,
) -> tuple[UUID, bool]:
    """Reserve at most one active run per document/fingerprint, without commit.

    This primitive is intended for P3's worker transaction; DO NOT call it
    manually in P1, because no DB worker consumes the newly queued run yet.
    """
    if not fingerprint.complete:
        raise ValueError("Cannot reserve a run with incomplete provenance")
    if not _SHA256.fullmatch(fingerprint.value):
        raise ValueError("Invalid processing fingerprint")
    if not pipeline_version.strip() or len(pipeline_version) > 64:
        raise ValueError("Invalid pipeline version")
    run_id = uuid4()
    inserted = (await session.execute(
        pg_insert(ProcessingRun).values(
            id=run_id, document_id=document_id,
            processing_fingerprint=fingerprint.value,
            pipeline_version=pipeline_version, status="queued", reuse_eligible=False,
        ).on_conflict_do_nothing(
            index_elements=["document_id", "processing_fingerprint"],
            index_where=text("status IN ('queued','running')"),
        ).returning(ProcessingRun.id)
    )).scalar_one_or_none()
    if inserted is not None:
        return inserted, True
    existing = (await session.execute(select(ProcessingRun.id).where(
        ProcessingRun.document_id == document_id,
        ProcessingRun.processing_fingerprint == fingerprint.value,
        ProcessingRun.status.in_(_ACTIVE),
    ))).scalar_one_or_none()
    if existing is None:
        raise RuntimeError("Processing reservation conflicted without an active run")
    return existing, False
