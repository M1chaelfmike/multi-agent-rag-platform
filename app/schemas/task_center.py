"""Typed Pydantic contracts for V5-native Task Center APIs."""
from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.document_management import CaptionOptions, TargetStage
from app.schemas.chunk_builds import Selection


ExecutableStage = Literal["MARKDOWN", "VLM_CAPTION", "CHUNK", "EMBEDDING", "MILVUS", "PUBLISHED"]
# AI is an independent job. It is never an upload target or a pipeline step.
RunStage = ExecutableStage | Literal["DOCUMENT_AI"]
TaskStage = TargetStage | Literal["DOCUMENT_AI"]
RunKind = Literal["bulk_update", "start", "continue", "reprocess", "document_ai"]
ChainStatus = Literal["pending_start", "queued", "running", "failed", "succeeded", "cancelled", "uploaded"]
StageVisualState = Literal[
    "pre_completed",
    "pending",
    "queued",
    "running",
    "succeeded",
    "reused",
    "failed",
    "cancelled",
    "skipped",
    "uninvolved",
]


class ActorView(BaseModel):
    actor_type: str = "unknown"
    actor_name: str | None = None
    actor_employee_id: str | None = None


class StageSegmentView(BaseModel):
    stage: TaskStage
    state: StageVisualState
    is_pre_stage: bool = False
    attempt_count: int = 0
    reused: bool = False
    reused_from_job_id: UUID | None = None
    reused_from_run_number: int | None = None
    artifact_count: int = 0
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    detail: dict = Field(default_factory=dict)


class RefreshBuildProgressView(BaseModel):
    build_id: UUID | None = None
    build_code: str | None = None
    label: str = ""
    strategy_id: str | None = None
    strategy_revision: str | None = None
    chunk_count: int = 0
    state: str = "pending"
    embedding_id: UUID | None = None
    stored_object_id: UUID | None = None
    message: str | None = None


class EmbeddingRefreshRunView(BaseModel):
    target_profile: dict | None = None
    target_profile_key: str | None = None
    total_builds: int = 0
    completed_builds: int = 0
    pending_builds: int = 0
    reused_builds: int = 0
    builds: list[RefreshBuildProgressView] = Field(default_factory=list)
    default_changed: bool = False
    current_default_matches: bool = True
    message: str | None = None
    parent_run_number: int | None = None
    updated_at: datetime | None = None


class TaskRunSummary(BaseModel):
    run_id: UUID
    run_number: int
    run_label: str
    run_kind: RunKind
    parent_run_id: UUID | None = None
    parent_run_number: int | None = None
    is_latest: bool = False
    start_stage: RunStage
    target_stage: RunStage
    current_stage: TaskStage
    state: str
    cancellation_requested: bool = False
    force_rebuild: bool = False
    attempt_count: int = 0
    initiator: ActorView
    executor_type: str = "worker"
    executor_label: str = "系统 Worker"
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None
    last_error: str | None = None
    stages: list[StageSegmentView] = Field(default_factory=list)
    refresh: EmbeddingRefreshRunView | None = None


class ProcessingChainSummary(BaseModel):
    chain_key: str
    document_id: UUID
    document_code: str
    document_name: str
    extension: Literal["pdf", "md"]
    confidential: bool
    source_version_id: UUID
    source_revision: int
    source_version_label: str
    upload_target_stage: TargetStage
    target_stage: TaskStage
    current_stage: TaskStage
    status: ChainStatus
    run_count: int
    latest_run: TaskRunSummary | None = None
    latest_ai_run: TaskRunSummary | None = None
    latest_initiator: ActorView | None = None
    updated_at: datetime
    uploaded_at: datetime
    can_start: bool = False
    can_continue: bool = False
    can_retry: bool = False
    can_cancel: bool = False
    can_reprocess: bool = False
    can_publish: bool = False
    context_kb_id: UUID | None = None


class TaskCenterStats(BaseModel):
    pending_start: int = 0
    queued: int = 0
    running: int = 0
    failed: int = 0
    succeeded: int = 0


class TaskChainListResponse(BaseModel):
    processing_defaults: dict | None = None
    items: list[ProcessingChainSummary]
    total: int
    stats: TaskCenterStats
    maximum_open_stage: TargetStage


class ProcessingChainDetailResponse(BaseModel):
    chain: ProcessingChainSummary
    runs: list[TaskRunSummary]
    maximum_open_stage: TargetStage


class RunAttemptView(BaseModel):
    attempt_id: UUID
    run_id: UUID
    stage: RunStage
    attempt_number: int
    state: str
    reused: bool = False
    reused_from_job_id: UUID | None = None
    artifact_ids: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    started_at: datetime
    finished_at: datetime | None = None
    duration_ms: int | None = None
    executor_label: str = "系统 Worker"


class TaskEventView(BaseModel):
    event_id: str
    document_id: UUID
    source_version_id: UUID | None = None
    run_id: UUID | None = None
    run_number: int | None = None
    stage: str | None = None
    attempt_number: int | None = None
    event_type: str
    state: str
    initiator: ActorView
    executor_type: str = "system"
    executor_label: str = "系统"
    duration_ms: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    detail: dict = Field(default_factory=dict)
    created_at: datetime


class TaskArtifactView(BaseModel):
    artifact_type: Literal["markdown", "chunk_build", "embedding", "milvus_resource", "index_version"]
    artifact_id: str
    label: str
    stage: ExecutableStage
    state: str
    reused: bool = False
    reused_from_run_number: int | None = None
    created_at: datetime | None = None
    metadata: dict = Field(default_factory=dict)


class RunDetailResponse(BaseModel):
    run: TaskRunSummary
    document_id: UUID
    document_code: str
    document_name: str
    extension: Literal["pdf", "md"]
    confidential: bool
    source_version_id: UUID
    source_revision: int
    source_version_label: str
    upload_target_stage: TargetStage
    context_kb_id: UUID | None = None
    can_continue: bool = False
    can_retry: bool = False
    can_cancel: bool = False
    can_reprocess: bool = False
    can_publish: bool = False
    maximum_open_stage: TargetStage


class ChunkOptions(CaptionOptions, extra="forbid"):
    analyze_images: bool | None = None
    chunkers: list[Selection] | None = Field(default=None, min_length=1, max_length=64)


class StartRunRequest(ChunkOptions):
    document_id: UUID
    source_version_id: UUID
    target_stage: ExecutableStage | None = None


class ContinueRunRequest(ChunkOptions):
    target_stage: ExecutableStage | None = None


class ReprocessRunRequest(ChunkOptions):
    start_stage: ExecutableStage = "MARKDOWN"
    target_stage: ExecutableStage | None = None


class RunActionResponse(BaseModel):
    run: TaskRunSummary
    action: Literal["start", "continue", "retry", "cancel", "reprocess"]
