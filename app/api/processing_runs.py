from typing import Annotated, Literal
from collections import Counter, defaultdict
from uuid import UUID
import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.api.model_dispatch import require_console_origin
from app.api.task_access import require_task_center_access
from app.db.bootstrap_runtime import bootstrap_store
from app.db.session import get_database_manager, get_db_session
from app.models.business import BatchDocument, Document, KnowledgeBase, KnowledgeBaseDocument, ProcessingRun
from app.models.chunks import ChunkBuild, DocumentChunk
from app.services.chunk_repository import load_final_markdown
from app.services.chunk_processor import parse_blocks
from app.services.structured_chunks import source_tables
from app.services.library_document_service import document_filename
from app.services.live_artifact_publication import stable_live_run_id
from app.services.model_dispatch import read_caption_snapshot, read_caption_snapshots
from app.services.model_registry import ModelError, public_snapshot
from app.services.original_pdf_storage import make_minio_client
from app.services.p3_durable_queue import LIVE_PIPELINE_VERSIONS, UNPINNED_PREFIX
from app.services.p3_execution_switch import get_execution_mode
from app.schemas.model_dispatch import CaptionRegeneration
from app.schemas.processing_run import ProcessingRunRetry, ProcessingRunRetryAccepted
from app.services.caption_regeneration import RecaptionError, caption_occurrence, enqueue_caption_regeneration, recaption_image_count
from app.services.model_availability import ModelUnavailableError
from app.services.model_directory import DirectoryError
from app.services.auto_index import auto_index_status, retry_auto_index
from app.services.operations_observations import run_observation
from app.services.processing_run_retry import retry_processing_run

router = APIRouter(
    prefix="/processing-runs",
    tags=["Processing Runs"],
    dependencies=[Depends(require_task_center_access)],
)


def require_legacy_v4_read_allowed():
    """Legacy V4 chunk rows cannot be mapped to V5 ResourcePredicates."""
    if bootstrap_store().managed:
        raise HTTPException(403, "V5_AUTHORIZED_READ_REQUIRED",
                            headers={"Cache-Control": "no-store"})


Session = Annotated[AsyncSession, Depends(get_db_session)]
Config = Annotated[Settings, Depends(get_settings)]
RunStatus = Literal["queued", "running", "completed", "failed", "interrupted", "cancelled"]


def run_summary(run: ProcessingRun) -> dict:
    summary = {name: getattr(run, name) for name in (
        "id", "document_id", "status", "quality_status", "error_message", "attempt_count",
        "max_attempts", "created_at", "started_at", "finished_at", "updated_at", "next_retry_at")}
    summary["can_retry"] = (run.status in {"failed", "interrupted"}
                            and run.pipeline_version in LIVE_PIPELINE_VERSIONS
                            and run.processing_fingerprint.startswith(UNPINNED_PREFIX))
    return summary


def read_current_stage(occurrence: BatchDocument | None, settings: Settings) -> str | None:
    if occurrence is None:
        return None
    root = settings.output_dir / occurrence.batch_id.hex / occurrence.id.hex
    try:
        state = json.loads((root / "pipeline_state.json").read_text(encoding="utf-8-sig"))
        return state.get("current_stage")
    except (ValueError, OSError, AttributeError):
        return None


@router.get("")
async def list_runs(
    session: Session,
    settings: Config,
    document_id: UUID | None = None,
    kb_id: UUID | None = None,
    status: RunStatus | None = None,
    chunk_build_id: UUID | None = None,
    include_details: bool = False,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
):
    if document_id is not None and await session.get(Document, document_id) is None:
        raise HTTPException(404, "DOCUMENT_NOT_FOUND")
    if kb_id is not None and await session.get(KnowledgeBase, kb_id) is None:
        raise HTTPException(404, "KNOWLEDGE_BASE_NOT_FOUND")
    conditions = []
    if document_id is not None:
        conditions.append(ProcessingRun.document_id == document_id)
    if kb_id is not None:
        conditions.append(select(KnowledgeBaseDocument.document_id).where(
            KnowledgeBaseDocument.document_id == ProcessingRun.document_id,
            KnowledgeBaseDocument.kb_id == kb_id,
        ).exists())
    if status is not None:
        conditions.append(ProcessingRun.status == status)
    if chunk_build_id is not None:
        conditions.append(select(ChunkBuild.id).where(
            ChunkBuild.id == chunk_build_id, ChunkBuild.processing_run_id == ProcessingRun.id,
        ).exists())
    total = (await session.execute(select(func.count()).select_from(ProcessingRun)
                                   .where(*conditions))).scalar_one()
    display_title = func.coalesce(func.nullif(Document.title, ""), document_filename())
    records = (await session.execute(select(ProcessingRun, display_title)
                                     .join(Document, Document.id == ProcessingRun.document_id)
                                     .where(*conditions)
                                     .order_by(ProcessingRun.created_at.desc(), ProcessingRun.id)
                                     .offset(offset).limit(limit))).all()
    items = [{**run_summary(run), "document_title": title} for run, title in records]
    if include_details and items:
        document_ids = {item["document_id"] for item in items}
        run_ids = [item["id"] for item in items]
        snapshots = await read_caption_snapshots(session, run_ids)
        memberships = (await session.execute(
            select(KnowledgeBaseDocument.document_id, KnowledgeBase.name)
            .join(KnowledgeBase, KnowledgeBase.id == KnowledgeBaseDocument.kb_id)
            .where(KnowledgeBaseDocument.document_id.in_(document_ids))
            .order_by(KnowledgeBase.name)
        )).all()
        names = defaultdict(list)
        for member, name in memberships:
            names[member].append(name)
        active_documents = {item["document_id"] for item in items if item["status"] != "completed"}
        stages = {}
        if active_documents:
            occurrences = (await session.scalars(
                select(BatchDocument).where(BatchDocument.document_id.in_(active_documents))
            )).all()
            stages = {stable_live_run_id(item.batch_id, item.id): item for item in occurrences}
        for item in items:
            item["model_config"] = public_snapshot(snapshots.get(item["id"]))
            item["kb_names"] = names[item["document_id"]]
            item["current_stage"] = read_current_stage(stages.get(item["id"]), settings)
    return {"items": items,
            "total": total, "offset": offset, "limit": limit}


@router.get("/{run_id}")
async def read_run(run_id: UUID, session: Session, settings: Config):
    run = await session.get(ProcessingRun, run_id)
    if run is None:
        raise HTTPException(404, "PROCESSING_RUN_NOT_FOUND")
    snapshot = await read_caption_snapshot(session, run_id)
    occurrences = (await session.execute(select(BatchDocument).where(
        BatchDocument.document_id == run.document_id
    ))).scalars().all()
    occurrence = caption_occurrence(run_id, occurrences)
    stage = read_current_stage(occurrence, settings)
    image_count = None
    if run.status == "completed" and get_execution_mode() == "durable":
        image_count = await asyncio.to_thread(recaption_image_count, settings, occurrence)
    return {**run_summary(run), "model_config": public_snapshot(snapshot), "current_stage": stage,
            "caption_regeneration_image_count": image_count,
            "auto_index": await auto_index_status(session, run_id),
            **await asyncio.to_thread(run_observation, occurrence, settings)}


@router.post("/{run_id}/regenerate-captions", status_code=202)
async def regenerate_captions(run_id: UUID, payload: CaptionRegeneration,
                              request: Request, session: Session, settings: Config):
    """Queue a new version from the selected run's parsed images."""
    require_console_origin(request, settings)
    if get_execution_mode() != "durable":
        raise HTTPException(409, "RECAPTION_REQUIRES_DURABLE_MODE")
    try:
        async with session.begin():
            return await enqueue_caption_regeneration(session, settings, run_id, payload)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RecaptionError as exc:
        code = str(exc)
        status = {"PROCESSING_RUN_NOT_FOUND": 404, "RECAPTION_STAGING_FAILED": 503,
                  "MODEL_DISPATCH_MIGRATION_REQUIRED": 503}.get(code, 409)
        raise HTTPException(status, code) from exc


@router.get("/{run_id}/content")
async def read_content(run_id: UUID, session: Session, settings: Config, include_summary: bool = False):
    require_legacy_v4_read_allowed()
    try:
        artifact, markdown = await load_final_markdown(get_database_manager(), run_id=run_id,
                                                       minio_client=make_minio_client(settings))
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    builds = (await session.execute(select(ChunkBuild).where(
        ChunkBuild.processing_run_id == run_id, ChunkBuild.status == "completed"
    ).order_by(ChunkBuild.created_at.desc(), ChunkBuild.id))).scalars().all()
    response = {"markdown": markdown, "document_id": artifact.document_id, "artifact_id": artifact.id,
                "chunk_builds": [{key: getattr(build, key) for key in (
                    "id", "chunker_version", "chunk_count", "config_sha256")} for build in builds]}
    if include_summary:
        counts = defaultdict(Counter)
        if builds:
            groups = await session.execute(
                select(DocumentChunk.chunk_build_id, DocumentChunk.block_kinds, func.count())
                .where(DocumentChunk.chunk_build_id.in_([build.id for build in builds]))
                .group_by(DocumentChunk.chunk_build_id, DocumentChunk.block_kinds)
            )
            for build_id, kinds, count in groups:
                for kind in set(kinds):
                    counts[build_id][kind] += count
        for build in response["chunk_builds"]:
            build["block_counts"] = dict(counts[build["id"]])
        response["integrity"] = {
            "image_count": sum(block.kind == "image" for block in parse_blocks(markdown, structured=True)),
            "table_count": sum(1 for _ in source_tables(markdown)),
        }
    return response


@router.get("/{run_id}/auto-index")
async def read_auto_index(run_id: UUID, session: Session, kb_id: UUID | None = None):
    return {"items": await auto_index_status(session, run_id, kb_id)}


@router.post("/{run_id}/auto-index/{kb_id}/retry", status_code=202)
async def retry_processing_auto_index(run_id: UUID, kb_id: UUID, request: Request, session: Session, settings: Config):
    require_console_origin(request, settings)
    try:
        async with session.begin():
            return await retry_auto_index(session, kb_id, run_id, settings=settings)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(404 if str(exc) == "AUTO_INDEX_REQUEST_NOT_FOUND" else 409, str(exc)) from exc


@router.get("/{run_id}/chunk-builds/{build_id}/chunks")
async def read_chunks(run_id: UUID, build_id: UUID, session: Session,
                      offset: Annotated[int, Query(ge=0)] = 0,
                      limit: Annotated[int, Query(ge=1, le=100)] = 20):
    require_legacy_v4_read_allowed()
    build = await session.get(ChunkBuild, build_id)
    if build is None or build.processing_run_id != run_id or build.status != "completed":
        raise HTTPException(404, "CHUNK_BUILD_NOT_FOUND")
    chunks = (await session.execute(select(DocumentChunk).where(
        DocumentChunk.chunk_build_id == build_id
    ).order_by(DocumentChunk.chunk_index).offset(offset).limit(limit))).scalars().all()
    return {"total": build.chunk_count, "items": [{key: getattr(chunk, key) for key in (
        "id", "chunk_index", "chunk_text", "heading_path", "block_kinds", "source_start_line",
        "source_end_line", "content_sha256", "char_count", "is_oversized")} for chunk in chunks]}


@router.post("/{run_id}/retry", status_code=202, response_model=ProcessingRunRetryAccepted)
async def retry_run(
    run_id: UUID,
    session: Annotated[AsyncSession, Depends(get_db_session)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: ProcessingRunRetry | None = None,
):
    """Resume a failed/interrupted durable task using the existing Worker.

    Completed/running/cancelled runs return 409. Repeated requests while queued
    return the existing queue entry without increasing the attempt budget.
    """
    try:
        async with session.begin():
            return await retry_processing_run(
                session, run_id=run_id, settings=settings,
                reason=(payload or ProcessingRunRetry()).reason,
            )
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
