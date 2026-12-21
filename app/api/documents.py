from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import WithJsonSchema
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.api.batch_processing import enqueue_batch_processing
from app.core.config import Settings, get_settings
from app.schemas.document import BatchRecord, BatchUploadResponse
from app.schemas.model_dispatch import CaptionSelection
from app.db.session import get_database_manager
from app.models.business import KnowledgeBase
from app.services.auto_index import auto_index_schema_ready
from app.services.kb_embedding import embedding_schema_ready, read_binding
from app.services.model_availability import ModelUnavailableError
from app.services.model_dispatch import vector_schema_ready
from app.services.model_directory import DirectoryError, resolve_locked_model, select_business
from app.services.model_registry import ModelError, caption_snapshot
from app.services.upload_service import load_batch, save_batch


from app.services.live_upload_registration import register_saved_upload_batch

from app.services.p3_execution_switch import get_execution_mode, schedule_auto_index_upload, schedule_uploaded_batch

router = APIRouter()

SwaggerUploadFile = Annotated[
    UploadFile,
    WithJsonSchema({
        "type": "string",
        "format": "binary",
    }),
]


@router.post(
    "/documents/upload",
    response_model=BatchUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents(
    request: Request,
    files: Annotated[
        list[SwaggerUploadFile],
        File(description="One or more PDF files"),
    ],
    settings: Annotated[Settings, Depends(get_settings)],
    kb_id: Annotated[UUID | None, Form()] = None,
    vlm_config: Annotated[str | None, Form(max_length=1000)] = None,
    auto_index: Annotated[bool, Form()] = False,
):
    """Upload PDFs and automatically enqueue the Batch processing pipeline."""
    raise HTTPException(
        409,
        "LEGACY_UPLOAD_DISABLED: use POST /api/v1/v5/documents",
    )
    snapshot = None
    if auto_index and (kb_id is None or get_execution_mode() != "durable"):
        raise HTTPException(409, "AUTO_INDEX_REQUIRES_DURABLE_KB_UPLOAD")
    if kb_id is not None or vlm_config is not None:
        from app.api.model_dispatch import require_console_origin

        require_console_origin(request, settings)
        if get_execution_mode() != "durable":
            raise HTTPException(409, "MODEL_SELECTION_REQUIRES_DURABLE_MODE")
        async with get_database_manager().session_factory() as session:
            if auto_index and not await auto_index_schema_ready(session):
                raise HTTPException(503, "AUTO_INDEX_MIGRATION_REQUIRED")
            if not await vector_schema_ready(session):
                raise HTTPException(503, "MODEL_DISPATCH_MIGRATION_REQUIRED")
            if kb_id is not None:
                kb = await session.get(KnowledgeBase, kb_id)
                if kb is None or kb.status != "active":
                    raise HTTPException(409, "KNOWLEDGE_BASE_NOT_ACTIVE")
                if auto_index and await embedding_schema_ready(session):
                    binding = await read_binding(session, kb_id)
                    if binding is not None:
                        try:
                            await resolve_locked_model(
                                session, settings, binding, "embedding", affected_operation="auto_index",
                            )
                        except ModelUnavailableError as exc:
                            raise HTTPException(exc.status, exc.to_detail()) from None
                        except DirectoryError as exc:
                            raise HTTPException(exc.status, str(exc)) from None
                        except ModelError as exc:
                            raise HTTPException(422, str(exc)) from exc
            if vlm_config is not None:
                try:
                    selection = CaptionSelection.model_validate_json(vlm_config)
                    model = await select_business(
                        session, settings, "vlm_caption", selection.provider, selection.model,
                        affected_operation="upload_caption",
                    )
                    snapshot = caption_snapshot(model, settings, selection.concurrency, selection.retries)
                except ValidationError as exc:
                    raise HTTPException(422, "VLM_SELECTION_INVALID") from exc
                except ModelUnavailableError as exc:
                    raise HTTPException(exc.status, exc.to_detail()) from None
                except DirectoryError as exc:
                    raise HTTPException(exc.status, str(exc)) from None
                except ModelError as exc:
                    raise HTTPException(422, str(exc)) from exc

    # save_batch performs synchronous file I/O; keep it off the event loop.
    batch: BatchRecord = await run_in_threadpool(
        save_batch,
        files,
        settings,
    )
    if auto_index:
        await schedule_auto_index_upload(settings, batch, kb_id=kb_id, model_config=snapshot)
        return BatchUploadResponse(**batch.model_dump(), processing_status="queued")
    # P1-05b: DB metadata must commit before local job enqueue.
    try:
        await register_saved_upload_batch(batch, settings)
    except Exception as exc:
        # Keep the saved files/task for explicit reconciliation; never enqueue
        # a fresh job which has no persistent PostgreSQL registration.
        raise HTTPException(
            status_code=503,
            detail={
                "code": "UPLOAD_DB_REGISTRATION_FAILED",
                "batch_id": batch.batch_id,
                "message": "Files were saved locally but not queued. Reconcile this batch before processing.",
            },
        ) from exc


    # This schedules the existing MinerU -> MinIO -> B4 -> final Markdown flow.
    # P3-02c: dispatch exactly once via the selected execution mode.
    if snapshot is None and kb_id is None:
        await schedule_uploaded_batch(settings, batch.batch_id)
    else:
        await schedule_uploaded_batch(settings, batch.batch_id, model_config=snapshot, kb_id=kb_id)

    # processing_status is the acceptance-time snapshot. Poll the Batch status
    # endpoint for the live state (queued/running/completed/partial_failed/failed).
    return BatchUploadResponse(
        **batch.model_dump(),
        processing_status="queued",
    )


@router.get(
    "/batches/{batch_id}",
    response_model=BatchRecord,
)
def get_batch(
    batch_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
):
    """Retrieve metadata about a batch of documents."""
    return load_batch(batch_id, settings)
