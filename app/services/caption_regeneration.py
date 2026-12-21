"""Append an image-caption run seeded from an existing, published parse."""
from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.models.business import BatchDocument, Document, DocumentArtifact, ProcessingRun, SourceFile, UploadBatch
from app.schemas.document import BatchRecord, DocumentRecord
from app.schemas.model_dispatch import CaptionRegeneration
from app.services.document_pipeline_service import extraction_stage_inputs, mineru_stage_inputs
from app.services.legacy_artifact_storage import stable_run_id
from app.services.live_artifact_publication import stable_live_run_id
from app.services.model_dispatch import read_caption_snapshot, vector_schema_ready, write_caption_snapshots
from app.services.model_directory import select_business
from app.services.model_registry import caption_settings, caption_snapshot
from app.services.p3_durable_queue import RECAPTION_PIPELINE_VERSION, enqueue_registered_live_batch
from app.services.pipeline_checkpoints import PipelineCheckpoints


class RecaptionError(ValueError):
    pass


def caption_occurrence(run_id: UUID, occurrences: list[BatchDocument]) -> BatchDocument | None:
    return next((item for item in occurrences if run_id in (
        stable_live_run_id(item.batch_id, item.id), stable_run_id(item.batch_id, item.id),
    )), None)


def _checked_file(root: Path, path: Path) -> Path:
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
    return path


def _json_file(root: Path, path: Path) -> dict:
    try:
        data = json.loads(_checked_file(root, path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE") from exc
    if not isinstance(data, dict):
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
    return data


def _read_manifest(settings: Settings, batch: str, document: str) -> dict:
    root = settings.mineru_dir
    folder = root / batch / document
    manifest = _json_file(root, folder / "result_manifest.json")
    refs = manifest.get("markdown_image_references")
    if (manifest.get("batch_id") != batch or manifest.get("document_id") != document
            or not isinstance(refs, list) or any(not isinstance(ref, str) for ref in refs)):
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
    return manifest


def recaption_image_count(settings: Settings, occurrence: BatchDocument | None) -> int | None:
    """Determine whether the completed run still has local data for regeneration."""
    if occurrence is None:
        return None
    batch, document = occurrence.batch_id.hex, occurrence.id.hex
    try:
        manifest = _read_manifest(settings, batch, document)
        result_dir = settings.mineru_dir / batch / document
        _checked_file(settings.mineru_dir, result_dir / "result.zip")
        _checked_file(settings.upload_dir, settings.upload_dir / batch / (document + ".pdf"))
        extracted = result_dir / "extracted"
        if not extracted.is_dir() or extracted.is_symlink():
            return None
        return len(set(manifest["markdown_image_references"]))
    except (OSError, RecaptionError):
        return None


def _copy_checked(source: Path, destination: Path, *, expected_sha: str, expected_size: int) -> None:
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as reader, destination.open("xb") as writer:
        while block := reader.read(1024 * 1024):
            total += len(block)
            if total > expected_size:
                raise RecaptionError("RECAPTION_SOURCE_INTEGRITY_MISMATCH")
            digest.update(block)
            writer.write(block)
    if total != expected_size or digest.hexdigest() != expected_sha:
        raise RecaptionError("RECAPTION_SOURCE_INTEGRITY_MISMATCH")


def _copy_extracted(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_dir():
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
    destination.mkdir()
    for path in source.rglob("*"):
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
            raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
        relative = destination / path.relative_to(source)
        if path.is_dir():
            relative.mkdir(parents=True, exist_ok=True)
        else:
            relative.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_checked_file(source, path), relative)


@dataclass
class StagedRun:
    batch_id: UUID
    occurrence_id: UUID
    directories: list[Path]
    task_file: Path | None = None

    def mkdir(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.mkdir()
        self.directories.append(path)

    def clean(self) -> None:
        if self.task_file is not None:
            self.task_file.unlink(missing_ok=True)
        for path in reversed(self.directories):
            shutil.rmtree(path)


def _copy_source(
    settings: Settings, source: BatchDocument, pdf: SourceFile, zip_artifact: DocumentArtifact,
    staged: StagedRun,
) -> tuple[Path, Path, list[Path]]:
    batch, document = staged.batch_id.hex, staged.occurrence_id.hex
    old_batch, old_document = source.batch_id.hex, source.id.hex
    old_mineru = settings.mineru_dir / old_batch / old_document
    old_output = settings.output_dir / old_batch / old_document
    manifest = _read_manifest(settings, old_batch, old_document)
    if not manifest["markdown_image_references"]:
        raise RecaptionError("RECAPTION_NO_IMAGES")

    upload_batch = settings.upload_dir / batch
    mineru_batch = settings.mineru_dir / batch
    output_batch = settings.output_dir / batch
    for folder in (upload_batch, mineru_batch, output_batch):
        staged.mkdir(folder)
    local_pdf = upload_batch / (document + ".pdf")
    _copy_checked(
        _checked_file(settings.upload_dir, settings.upload_dir / old_batch / (old_document + ".pdf")),
        local_pdf, expected_sha=pdf.sha256, expected_size=pdf.size_bytes,
    )
    mineru = mineru_batch / document
    mineru.mkdir()
    zip_path = mineru / "result.zip"
    _copy_checked(_checked_file(settings.mineru_dir, old_mineru / "result.zip"), zip_path,
                  expected_sha=zip_artifact.sha256, expected_size=zip_artifact.size_bytes)
    extracted = mineru / "extracted"
    source_tree = old_mineru / "extracted"
    if not source_tree.resolve().is_relative_to(settings.mineru_dir.resolve()):
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
    _copy_extracted(source_tree, extracted)
    result_path = mineru / "result_manifest.json"
    result_path.write_text(json.dumps({**manifest, "batch_id": batch, "document_id": document},
                                      ensure_ascii=False, indent=2), encoding="utf-8")
    outputs = [result_path, extracted]
    recovery = old_mineru / "text_recovery_manifest.json"
    if recovery.exists():
        result_recovery = mineru / recovery.name
        shutil.copyfile(_checked_file(settings.mineru_dir, recovery), result_recovery)
        outputs.append(result_recovery)

    output = output_batch / document
    output.mkdir()
    annotated = old_output / "assets_with_table_descriptions.md"
    if annotated.exists():
        source_markdown = _checked_file(settings.output_dir, annotated).read_text(encoding="utf-8")
        old_prefix = f"/api/v1/assets/documents/{old_batch}/{old_document}/images/"
        new_prefix = f"/api/v1/assets/documents/{batch}/{document}/images/"
        annotated_target = output / annotated.name
        annotated_target.write_text(source_markdown.replace(old_prefix, new_prefix), encoding="utf-8")
        outputs.append(annotated_target)

    task = BatchRecord(
        batch_id=batch, created_at=datetime.now(timezone.utc), total_documents=1,
        documents=[DocumentRecord(document_id=document, filename=source.original_filename,
                                  size_bytes=pdf.size_bytes, stored_path=f"uploads/{batch}/{document}.pdf")],
    )
    settings.task_dir.mkdir(parents=True, exist_ok=True)
    task_path = settings.task_dir / (batch + ".json")
    with task_path.open("x", encoding="utf-8") as file:
        staged.task_file = task_path
        file.write(task.model_dump_json(indent=2))
    return local_pdf, zip_path, outputs


async def stage_caption_run(settings: Settings, source: BatchDocument, pdf: SourceFile,
                            zip_artifact: DocumentArtifact, staged: StagedRun) -> None:
    batch, document = staged.batch_id.hex, staged.occurrence_id.hex
    local_pdf, zip_path, outputs = await asyncio.to_thread(_copy_source, settings, source, pdf, zip_artifact, staged)
    state = {"batch_id": batch, "document_id": document, "status": "queued", "current_stage": None}
    path = settings.output_dir / batch / document / "pipeline_state.json"
    checkpoints = PipelineCheckpoints(path, state, settings.DATA_DIR)
    await checkpoints.start("mineru", inputs=await mineru_stage_inputs(settings, local_pdf, source.original_filename))
    await checkpoints.complete("mineru", [zip_path])
    await checkpoints.start("extract_and_recover", inputs=extraction_stage_inputs(settings))
    await checkpoints.complete("extract_and_recover", outputs)
    state["current_stage"] = None
    checkpoints.save()


async def enqueue_caption_regeneration(session: AsyncSession, settings: Settings, run_id: UUID,
                                       payload: CaptionRegeneration) -> dict:
    # The source row serializes submissions with the same idempotency key.
    run = await session.get(ProcessingRun, run_id, with_for_update=True)
    if run is None:
        raise RecaptionError("PROCESSING_RUN_NOT_FOUND")
    if run.status != "completed":
        raise RecaptionError("RECAPTION_REQUIRES_COMPLETED_RUN")
    if not await vector_schema_ready(session):
        raise RecaptionError("MODEL_DISPATCH_MIGRATION_REQUIRED")

    request_key = f"recaption:{run_id.hex}:{payload.request_id.hex}"
    prior = (await session.execute(
        select(BatchDocument).join(UploadBatch, UploadBatch.id == BatchDocument.batch_id)
        .where(UploadBatch.idempotency_key == request_key)
    )).scalar_one_or_none()
    if prior is not None:
        prior_id = stable_live_run_id(prior.batch_id, prior.id)
        config = await read_caption_snapshot(session, prior_id)
        if not config or (config["provider"], config["model"], config.get("caption_language")) != (
            payload.provider, payload.model, payload.language,
        ):
            raise RecaptionError("RECAPTION_REQUEST_CONFLICT")
        prior_run = await session.get(ProcessingRun, prior_id)
        return {"run_id": prior_id, "source_run_id": run_id, "status": prior_run.status}

    occurrences = (await session.scalars(select(BatchDocument).where(BatchDocument.document_id == run.document_id))).all()
    source = caption_occurrence(run_id, occurrences)
    count = await asyncio.to_thread(recaption_image_count, settings, source)
    if count is None:
        raise RecaptionError("RECAPTION_LOCAL_SOURCE_UNAVAILABLE")
    if count == 0:
        raise RecaptionError("RECAPTION_NO_IMAGES")
    artifacts = (await session.scalars(
        select(DocumentArtifact).where(
            DocumentArtifact.processing_run_id == run_id,
            DocumentArtifact.document_id == run.document_id,
            DocumentArtifact.artifact_type.in_(("result_zip", "final_markdown")),
            DocumentArtifact.status == "available", DocumentArtifact.verified_at.is_not(None),
        )
    )).all()
    zips = [item for item in artifacts if item.artifact_type == "result_zip"]
    if len(zips) != 1 or not any(item.artifact_type == "final_markdown" for item in artifacts):
        raise RecaptionError("RECAPTION_SOURCE_ARTIFACTS_UNVERIFIED")
    pdf = (await session.scalars(
        select(SourceFile).join(Document, Document.source_file_id == SourceFile.id)
        .where(Document.id == run.document_id)
    )).one()
    model = await select_business(
        session, settings, "vlm_caption", payload.provider, payload.model,
        lock=True, legacy_if_unmigrated=True, affected_operation="recaption",
    )
    snapshot = {**caption_snapshot(model, settings), "caption_language": payload.language,
                "regenerated_from_run_id": str(run_id)}
    target_settings = caption_settings(settings, snapshot, model=model)
    staged = StagedRun(uuid4(), uuid4(), [])
    try:
        await stage_caption_run(target_settings, source, pdf, zips[0], staged)
        session.add(UploadBatch(
            id=staged.batch_id, status="local_registered", total_documents=1, idempotency_key=request_key,
        ))
        await session.flush()
        session.add(BatchDocument(
            id=staged.occurrence_id, batch_id=staged.batch_id, document_id=run.document_id,
            original_filename=source.original_filename, position=0, status="local_registered",
        ))
        await session.flush()
        queued = await enqueue_registered_live_batch(session, batch_id=staged.batch_id,
                                                    pipeline_version=RECAPTION_PIPELINE_VERSION)
        await write_caption_snapshots(session, queued.run_ids, snapshot)
    except (OSError, UnicodeError) as exc:
        await asyncio.to_thread(staged.clean)
        raise RecaptionError("RECAPTION_STAGING_FAILED") from exc
    except Exception:
        await asyncio.to_thread(staged.clean)
        raise
    return {"run_id": queued.run_ids[0], "source_run_id": run_id, "status": "queued"}
