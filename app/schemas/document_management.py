"""Typed S7.8 API contracts. Selectors contain stable identities, never storage names."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.document_ai import DocumentAIInfo


class StrategyConfig(BaseModel):
    strategy_id: str
    display_name: str
    strategy_revision: str


class EmbeddingConfig(BaseModel):
    identity: str
    display_name: str
    provider: str
    model: str
    revision: str
    dimension: int
    metric: Literal["cosine", "l2", "ip"]
    binding_revision: int = Field(ge=0)
    target_space: str


class VlmModelConfig(BaseModel):
    id: UUID
    display_name: str
    api_model_name: str
    provider_id: str
    enabled: bool = True


class EnabledConfigurationView(BaseModel):
    chunkers: list[StrategyConfig]
    embeddings: list[EmbeddingConfig]
    vlm_models: list[VlmModelConfig] = Field(default_factory=list)


LEGACY_VLM_MAX_TOKENS = 512
DEFAULT_VLM_MAX_TOKENS = 2048
VlmMaxTokens = Annotated[int, Field(strict=True, ge=1, le=2048)]


class CaptionOptions(BaseModel):
    vlm_max_tokens: VlmMaxTokens | None = None
    vlm_thinking: Literal["enabled", "disabled"] | None = None
    vlm_prompt_version: Literal["G1-P1"] | None = None


class RegenerateCaptionsRequest(CaptionOptions):
    vlm_model_id: UUID | None = None
    target_stage: Literal["VLM_CAPTION", "CHUNK", "EMBEDDING", "MILVUS", "PUBLISHED"] = "VLM_CAPTION"


class DocumentCardView(BaseModel):
    document_id: UUID
    name: str
    extension: Literal["pdf", "md"]
    size_bytes: int
    updated_at: datetime


class DocumentPage(BaseModel):
    items: list[DocumentCardView]
    total: int


class SourceVersionView(BaseModel):
    source_version_id: UUID
    revision: int
    filename: str
    extension: Literal["pdf", "md"]
    mime_type: str
    size_bytes: int
    sha256: str
    created_at: datetime
    current: bool


class KBLinkView(BaseModel):
    kb_id: UUID
    name: str
    slug: str
    visibility: str
    retrieval_enabled: bool = True
    has_pending_update: bool


class MatrixCellView(BaseModel):
    chunker_id: str
    chunker_revision: str
    embedding_identity: str
    status: Literal["processed", "stale", "unprocessed"]
    build_id: UUID | None = None
    embedding_id: UUID | None = None
    effective_index_version_id: UUID | None = None
    source_revision: int | None = None


class ProcessingMatrixView(BaseModel):
    source_version_id: UUID
    source_revision: int
    cells: list[MatrixCellView]


class MarkdownVersionView(BaseModel):
    markdown_id: UUID
    source_version_id: UUID
    source_revision: int
    kind: Literal["mineru", "direct_md"]
    created_at: datetime


class ChunkView(BaseModel):
    span: dict | None = None
    params: dict | None = None
    markdown_id: UUID | None = None
    source_version_id: UUID | None = None
    source_extension: str | None = None
    seq: int
    chunk_id: UUID
    text: str
    metadata: dict
    build_id: UUID
    strategy_id: str
    strategy_revision: str
    index_version_id: UUID | None = None
    stale: bool


class ChunkPage(BaseModel):
    items: list[ChunkView]
    total: int
    next_cursor: int | None
    stale: bool


class HistoryAttempt(BaseModel):
    stage_row_id: UUID
    attempt_row_id: UUID
    stage: str
    attempt_number: int
    state: str
    started_at: datetime | None
    finished_at: datetime | None
    duration_ms: int | None
    error_code: str | None


class ProcessingHistoryEvent(BaseModel):
    source_version_id: UUID | None = None
    revision: int | None = None
    run_kind: str | None = None
    parent_job_id: UUID | None = None
    target_stage: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    skipped_stages: list[str] | None = None
    attempts: list[HistoryAttempt] | None = None
    event_id: str
    kind: str
    state: str
    created_at: datetime
    parent_id: str | None = None
    actor_type: str | None = None
    actor_name: str | None = None
    actor_employee_id: str | None = None
    executor_type: str | None = None
    executor_label: str | None = None
    job_id: UUID | None = None
    run_number: int | None = None
    attempt_number: int | None = None
    stage: str | None = None
    duration_ms: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    detail: dict = {}


class DocumentDetailView(BaseModel):
    document_id: UUID
    name: str
    extension: Literal["pdf", "md"]
    mime_type: str
    size_bytes: int
    latest_source_revision: int
    updated_at: datetime
    status: Literal["normal", "stale"]
    matrix: ProcessingMatrixView
    knowledge_bases: list[KBLinkView]


class UploadView(BaseModel):
    document: DocumentDetailView
    source_version_id: UUID
    processing_entry_id: UUID


class BulkUpdateItem(BaseModel):
    document_id: UUID
    update_job_id: UUID | None
    missing: list[dict]
    state: Literal["queued", "already_queued", "up_to_date", "failed"]
    error: str | None = None


class BulkUpdateResponse(BaseModel):
    scanned: int
    queued: int
    up_to_date: int
    items: list[BulkUpdateItem]


class DeleteAccepted(BaseModel):
    job_id: UUID
    document_id: UUID
    state: str


class DeleteStatus(BaseModel):
    job_id: UUID
    document_id: UUID
    state: str
    attempt: int
    last_error: str | None
    resources: list[dict]
    plan: dict


class MultiRetrievalRequest(BaseModel):
    kb_id: UUID
    chunker_id: str = Field(min_length=1, max_length=64)
    embedding_identity: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(default=10, ge=1, le=100)


class RetrievalHit(BaseModel):
    document_id: UUID
    canonical_document_id: UUID
    chunk_id: UUID
    seq: int
    text: str
    score: float
    index_version_id: UUID
    build_id: UUID
    embedding_id: UUID


class MultiRetrievalResponse(BaseModel):
    kb_id: UUID
    chunker_id: str
    embedding_identity: str
    index_versions: list[UUID]
    available_documents: int
    skipped_documents: list[UUID]
    items: list[RetrievalHit]
    message: str | None = None


TargetStage = Literal[
    "UPLOAD", "MARKDOWN", "VLM_CAPTION", "CHUNK", "EMBEDDING", "MILVUS", "PUBLISHED",
]


class WorkspaceDocumentCard(BaseModel):
    display_title: str | None = None
    document_id: UUID
    name: str
    extension: Literal["pdf", "md"]
    size_bytes: int
    confidential: bool
    latest_source_revision: int
    updated_at: datetime
    upload_state: Literal["uploaded"]
    linked_kb_count: int | None = None
    retrieval_enabled: bool | None = None


class WorkspaceDocumentPage(BaseModel):
    items: list[WorkspaceDocumentCard]
    total: int


class WorkspaceDocumentCandidate(BaseModel):
    display_title: str | None = None
    document_id: UUID
    name: str
    extension: Literal["pdf", "md"]
    size_bytes: int
    confidential: bool
    latest_source_revision: int
    updated_at: datetime


class WorkspaceDocumentCandidatePage(BaseModel):
    items: list[WorkspaceDocumentCandidate]
    total: int


class UploadedSourceView(BaseModel):
    source_version_id: UUID
    revision: int
    filename: str
    extension: Literal["pdf", "md"]
    mime_type: str
    size_bytes: int
    sha256: str
    target_stage: TargetStage
    created_at: datetime
    current: bool


class WorkspaceKBLink(BaseModel):
    kb_id: UUID
    name: str
    slug: str
    visibility: str
    kb_confidential: bool
    state: str
    retrieval_enabled: bool = True


class WorkspacePermissions(BaseModel):
    can_manage: bool
    can_manage_confidentiality: bool
    can_delete: bool
    can_update_embedding: bool = False


class WorkspaceDocumentDetail(BaseModel):
    display_title: str | None = None
    ai_info: DocumentAIInfo | None = None
    document_id: UUID
    name: str
    extension: Literal["pdf", "md"]
    mime_type: str
    size_bytes: int
    confidential: bool
    latest_source_revision: int
    updated_at: datetime
    upload_state: Literal["uploaded"]
    upload_status: str
    current_source: UploadedSourceView | None
    knowledge_bases: list[WorkspaceKBLink]
    permissions: WorkspacePermissions


class DocumentUploadAccepted(BaseModel):
    document_id: UUID
    source_version_id: UUID
    confidential: bool
    target_stage: TargetStage
    upload_state: Literal["uploaded"]
    upload_status: str
    kb_ids: list[UUID]
    auto_started: bool = False
    run_id: UUID | None = None
    run_number: int | None = None


class DocumentReplacementAccepted(BaseModel):
    document_id: UUID
    source_version_id: UUID
    target_stage: TargetStage
    upload_state: Literal["uploaded"]
    upload_status: str
    auto_started: bool = False
    run_id: UUID | None = None
    run_number: int | None = None


class DocumentLinkAccepted(BaseModel):
    document_id: UUID
    kb_id: UUID
    state: Literal["linked", "already_linked"]


class UploadKBOption(BaseModel):
    kb_id: UUID
    name: str
    visibility: str
    confidential: bool


class DocumentUploadOptions(BaseModel):
    processing_defaults: dict | None = None
    knowledge_bases: list[UploadKBOption]
    can_confidential: bool
    maximum_open_stage: TargetStage
    stages: list[TargetStage]


class ConfidentialityUpdate(BaseModel):
    confidential: bool
    kb_id: UUID | None = None
    confirm: bool


class RetrievalEnabledUpdate(BaseModel):
    kb_id: UUID
    retrieval_enabled: bool
