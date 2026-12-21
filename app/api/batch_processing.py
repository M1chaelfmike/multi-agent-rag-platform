import asyncio
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.services.batch_processing_service import run_batch_pipeline

from app.services.p3_execution_switch import (
    schedule_batch_processing_request, get_durable_batch_status,
    get_durable_document_status, require_durable_result_ready,
)


router = APIRouter(
    prefix="/batches",
    tags=["Batch Processing"],
)

logger = logging.getLogger(__name__)

# Single-process development scheduler. Run Uvicorn with --workers 1.
# All Batch pipelines share this lock because MinerU/VLM use the same GPU.
_gpu_lock = asyncio.Lock()

# batch_id -> {"task": asyncio.Task, "status": "queued" | "running"}
_active_jobs: dict[str, dict] = {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_id(value: str) -> None:
    if re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise HTTPException(
            status_code=422,
            detail="Invalid identifier",
        )


def _batch_metadata(settings: Settings, batch_id: str) -> dict:
    _validate_id(batch_id)
    path = settings.task_dir / f"{batch_id}.json"

    if not path.is_file():
        raise HTTPException(status_code=404, detail="Batch not found")

    try:
        batch = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail="Invalid batch metadata",
        ) from exc

    if batch.get("batch_id") != batch_id:
        raise HTTPException(status_code=409, detail="Batch ID mismatch")

    return batch


def _require_document(
    settings: Settings,
    batch_id: str,
    document_id: str,
) -> None:
    _validate_id(document_id)
    batch = _batch_metadata(settings, batch_id)

    if not any(
        doc.get("document_id") == document_id
        for doc in batch.get("documents", [])
    ):
        raise HTTPException(
            status_code=404,
            detail="Document not found in batch",
        )


def _state_path(settings: Settings, batch_id: str) -> Path:
    return settings.output_dir / batch_id / "batch_state.json"


def _read_state(path: Path) -> dict | None:
    if not path.is_file():
        return None

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid processing state: {path.name}",
        ) from exc

    if not isinstance(value, dict):
        raise HTTPException(
            status_code=500,
            detail=f"Invalid processing state: {path.name}",
        )
    return value


def _write_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temp.replace(path)


def _write_failure(
    settings: Settings,
    batch_id: str,
    error: str,
    status: str = "failed",
) -> None:
    path = _state_path(settings, batch_id)
    state = _read_state(path) or {"batch_id": batch_id}
    state.update({
        "status": status,
        "error": error,
        "updated_at": _now(),
    })
    _write_state(path, state)


async def _process_batch(settings: Settings, batch_id: str) -> None:
    try:
        # Only one Batch can use the MinerU/VLM GPU pipeline at a time.
        async with _gpu_lock:
            active = _active_jobs.get(batch_id)
            if active is not None:
                active["status"] = "running"

            await run_batch_pipeline(
                settings=settings,
                batch_id=batch_id,
            )

    except asyncio.CancelledError:
        _write_failure(
            settings,
            batch_id,
            "Processing task was cancelled; it can be resumed with POST /process",
            status="interrupted",
        )
        raise

    except Exception as exc:
        logger.exception("Batch processing failed: %s", batch_id)
        _write_failure(
            settings,
            batch_id,
            f"{type(exc).__name__}: {exc}",
        )

    finally:
        current = asyncio.current_task()
        active = _active_jobs.get(batch_id)
        if active is not None and active.get("task") is current:
            _active_jobs.pop(batch_id, None)


def enqueue_batch_processing(settings: Settings, batch_id: str) -> dict:
    """Persist a queued state and schedule one Batch pipeline in this process."""
    batch = _batch_metadata(settings, batch_id)

    active = _active_jobs.get(batch_id)
    if active is not None and not active["task"].done():
        raise HTTPException(
            status_code=409,
            detail="Batch is already queued or running",
        )

    state_path = _state_path(settings, batch_id)
    previous_state = _read_state(state_path)
    if previous_state and previous_state.get("status") == "completed":
        raise HTTPException(
            status_code=409,
            detail="Batch processing has already completed",
        )

    # Obtain the running loop before writing a queued state. This avoids leaving
    # a misleading queued record if the function is called outside async context.
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="No active event loop is available for task scheduling",
        ) from exc

    now = _now()
    queued_state = {
        "batch_id": batch_id,
        "status": "queued",
        "queued_at": now,
        "updated_at": now,
        "total_documents": len(batch.get("documents", [])),
        "processed_documents": 0,
        "current_document_id": None,
        "documents": [
            {
                "document_id": doc["document_id"],
                "filename": doc.get("filename"),
                "status": "pending",
            }
            for doc in batch.get("documents", [])
        ],
    }
    _write_state(state_path, queued_state)

    try:
        task = loop.create_task(
            _process_batch(settings, batch_id),
            name=f"batch-pipeline-{batch_id}",
        )
    except Exception as exc:
        _write_failure(
            settings,
            batch_id,
            f"Task scheduling failed: {type(exc).__name__}: {exc}",
        )
        raise HTTPException(
            status_code=503,
            detail="Batch was uploaded but processing could not be scheduled",
        ) from exc

    _active_jobs[batch_id] = {
        "task": task,
        "status": "queued",
    }

    return {
        "batch_id": batch_id,
        "status": "queued",
        "message": "Batch processing accepted",
    }


def recover_pending_batches(settings: Settings) -> int:
    """Resume queued/running/interrupted jobs left by a previous server process."""
    if not settings.task_dir.is_dir():
        return 0

    recovered = 0
    for manifest_path in sorted(settings.task_dir.glob("*.json")):
        batch_id = manifest_path.stem
        if re.fullmatch(r"[0-9a-f]{32}", batch_id) is None:
            continue

        state_path = _state_path(settings, batch_id)
        try:
            state = _read_state(state_path)
            if not state or state.get("status") not in {
                "queued", "running", "interrupted"
            }:
                continue

            enqueue_batch_processing(settings, batch_id)
            recovered += 1
            logger.warning("Recovered interrupted Batch: %s", batch_id)

        except Exception:
            logger.exception("Could not recover Batch: %s", batch_id)

    return recovered


@router.post("/{batch_id}/process", status_code=202)
async def start_batch_processing(
    batch_id: str,
    settings: Settings = Depends(get_settings),
):
    return await schedule_batch_processing_request(settings, batch_id)


@router.get("/{batch_id}/status")
async def get_batch_processing_status(
    batch_id: str,
    settings: Settings = Depends(get_settings),
):
    _batch_metadata(settings, batch_id)
    # P3-02c: prefer authoritative P3 DB status if present.
    durable = await get_durable_batch_status(batch_id)
    if durable is not None:
        return durable

    active = _active_jobs.get(batch_id)
    path = _state_path(settings, batch_id)
    state = _read_state(path)

    if active and active["status"] == "queued":
        return state or {"batch_id": batch_id, "status": "queued"}

    if active and active["status"] == "running":
        if state and state.get("status") == "running":
            return state
        return {"batch_id": batch_id, "status": "running"}

    if state is None:
        return {"batch_id": batch_id, "status": "not_started"}

    # If there is no in-memory task but the persisted state is non-terminal,
    # the previous server process stopped before finishing this Batch.
    if state.get("status") in {"queued", "running"}:
        state.update({
            "status": "interrupted",
            "message": "No active job exists in this server process; POST /process to resume",
            "updated_at": _now(),
        })
        _write_state(path, state)

    return state


@router.get("/{batch_id}/documents/{document_id}/status")
async def get_document_processing_status(
    batch_id: str,
    document_id: str,
    settings: Settings = Depends(get_settings),
):
    _require_document(settings, batch_id, document_id)
    # P3-02c: per-document state from PostgreSQL when P3 owns the batch.
    durable = await get_durable_document_status(batch_id, document_id)
    if durable is not None:
        return durable

    path = (
        settings.output_dir
        / batch_id
        / document_id
        / "pipeline_state.json"
    )
    state = _read_state(path)

    if state is None:
        return {
            "batch_id": batch_id,
            "document_id": document_id,
            "status": "pending",
        }

    return state


@router.get("/{batch_id}/documents/{document_id}/result")
async def download_document_result(
    batch_id: str,
    document_id: str,
    settings: Settings = Depends(get_settings),
):
    _require_document(settings, batch_id, document_id)
    # P3-02c: never expose a local final.md before fenced publication.
    await require_durable_result_ready(batch_id, document_id)

    output_dir = settings.output_dir / batch_id / document_id
    state = _read_state(output_dir / "pipeline_state.json")

    if not state or state.get("status") != "completed":
        raise HTTPException(
            status_code=409,
            detail="Document processing is not completed",
        )

    final_path = output_dir / "final.md"
    if not final_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Final Markdown not found",
        )

    return FileResponse(
        path=final_path,
        media_type="text/markdown; charset=utf-8",
        filename=f"{document_id}.md",
    )
