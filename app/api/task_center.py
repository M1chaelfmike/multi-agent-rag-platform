"""V5-native Task Center API routes (strictly separated from legacy V4 /processing-runs)."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query

from app.api.authentication import NO_STORE
from app.api.private_assets import Private, respond
from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.task_center import (
    ContinueRunRequest,
    ProcessingChainDetailResponse,
    ReprocessRunRequest,
    RunActionResponse,
    RunAttemptView,
    RunDetailResponse,
    StageSegmentView,
    StartRunRequest,
    TaskArtifactView,
    TaskChainListResponse,
    TaskEventView,
)
from app.services.document_stages import StageLocked
from app.services.task_center import (
    TaskAccessDenied,
    TaskCenterService,
    TaskConflict,
    TaskNotFound,
    TaskValidationError,
)


router = APIRouter(prefix="/v5/tasks", tags=["V5 Task Center"])


async def _resolved(value):
    return value


async def _task_value(operation):
    try:
        return await operation
    except ConfigurationError as exc:
        raise HTTPException(exc.status, str(exc), headers=NO_STORE) from None
    except TaskNotFound:
        raise HTTPException(404, "NOT_FOUND", headers=NO_STORE) from None
    except TaskAccessDenied as exc:
        raise HTTPException(403, str(exc) or "FORBIDDEN", headers=NO_STORE) from None
    except (TaskConflict, StageLocked) as exc:
        raise HTTPException(409, str(exc), headers=NO_STORE) from None
    except TaskValidationError as exc:
        raise HTTPException(400, str(exc), headers=NO_STORE) from None


async def _task_response(api: Private, operation, *, denial: str, status: int = 200):
    value = await _task_value(operation)
    return await respond(api, _resolved(value), denial=denial, status=status)


@router.get("/chains", response_model=TaskChainListResponse)
async def list_chains(
    api: Private,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    q: Annotated[str | None, Query(max_length=255)] = None,
    status: Annotated[str | None, Query(pattern="^(pending_start|queued|running|failed|succeeded|cancelled|uploaded)$")] = None,
    stage: Annotated[str | None, Query(pattern="^(UPLOAD|MARKDOWN|VLM_CAPTION|CHUNK|EMBEDDING|MILVUS|VECTOR_INDEX|PUBLISHED|DOCUMENT_AI)$")] = None,
    initiator: Annotated[str | None, Query(max_length=120)] = None,
    run_number: Annotated[int | None, Query(ge=1)] = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).list_chains(
                limit=limit, offset=offset, q=q, status=status, stage=stage,
                initiator=initiator, run_number=run_number,
                date_from=date_from, date_to=date_to,
            )
    return await _task_response(api, op(), denial="tasks.chains.list")


@router.get("/chains/{document_id}/{source_version_id}", response_model=ProcessingChainDetailResponse)
async def chain_detail(document_id: UUID, source_version_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).get_chain_detail(document_id, source_version_id)
    return await _task_response(api, op(), denial="tasks.chains.detail")


@router.post("/runs/start", response_model=RunActionResponse, status_code=202)
async def start_run(request: StartRunRequest, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).start_run(
                request.document_id, request.source_version_id,
                target_stage=request.target_stage, chunkers=request.chunkers, analyze_images=request.analyze_images,
                caption_options=request,
            )
    return await _task_response(api, op(), denial="tasks.runs.start", status=202)


@router.get("/runs/{run_id}", response_model=RunDetailResponse)
async def run_detail(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).get_run_detail(run_id)
    return await _task_response(api, op(), denial="tasks.runs.detail")


@router.get("/runs/{run_id}/stages", response_model=list[StageSegmentView])
async def run_stages(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).get_run_stages(run_id)
    return await _task_response(api, op(), denial="tasks.runs.stages")


@router.get("/runs/{run_id}/attempts", response_model=list[RunAttemptView])
async def run_attempts(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).get_run_attempts(run_id)
    return await _task_response(api, op(), denial="tasks.runs.attempts")


@router.get("/runs/{run_id}/events", response_model=list[TaskEventView])
async def run_events(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).get_run_events(run_id)
    return await _task_response(api, op(), denial="tasks.runs.events")


@router.get("/runs/{run_id}/artifacts", response_model=list[TaskArtifactView])
async def run_artifacts(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).get_run_artifacts(run_id)
    return await _task_response(api, op(), denial="tasks.runs.artifacts")


@router.post("/runs/{run_id}/continue", response_model=RunActionResponse, status_code=202)
async def continue_run(run_id: UUID, request: ContinueRunRequest, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).continue_run(
                run_id, target_stage=request.target_stage, chunkers=request.chunkers, analyze_images=request.analyze_images,
                caption_options=request,
            )
    return await _task_response(api, op(), denial="tasks.runs.continue", status=202)


@router.post("/runs/{run_id}/retry", response_model=RunActionResponse, status_code=202)
async def retry_run(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).retry_run(run_id)
    return await _task_response(api, op(), denial="tasks.runs.retry", status=202)


@router.post("/runs/{run_id}/cancel", response_model=RunActionResponse)
async def cancel_run(run_id: UUID, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).cancel_run(run_id)
    return await _task_response(api, op(), denial="tasks.runs.cancel")


@router.post("/runs/{run_id}/reprocess", response_model=RunActionResponse, status_code=202)
async def reprocess_run(run_id: UUID, request: ReprocessRunRequest, api: Private):
    async def op():
        async with api.transaction():
            return await TaskCenterService(api).reprocess_run(
                run_id, start_stage=request.start_stage, target_stage=request.target_stage, chunkers=request.chunkers, analyze_images=request.analyze_images,
                caption_options=request,
            )
    return await _task_response(api, op(), denial="tasks.runs.reprocess", status=202)
