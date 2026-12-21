"""Typed Phase 5 retrieval, freshness, and incremental refresh API contracts."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.schemas.document_management import TargetStage
from app.schemas.task_center import TaskRunSummary


class EmbeddingProfileView(BaseModel):
    profile_key: str
    identity: str
    provider: str
    provider_display_name: str
    model: str
    display_name: str
    revision: str
    revision_status: str
    dimension: int
    metric: Literal["cosine", "l2", "ip"]
    binding_revision: int
    target_space: str
    contract_version: str
    is_default: bool = False


class RerankerOptionView(BaseModel):
    display_name: str
    model: str
    available: bool
    reason: str | None = None


class ChunkBuildOptionView(BaseModel):
    build_id: UUID
    build_code: str
    label: str
    strategy_id: str
    strategy_display_name: str
    strategy_revision: str
    chunk_count: int
    verification_state: str
    created_at: datetime
    is_effective: bool
    embedding_count: int = 0


class EmbeddingOptionView(BaseModel):
    embedding_id: UUID
    build_id: UUID
    profile_key: str
    label: str
    provider: str
    provider_display_name: str
    model: str
    revision: str
    revision_status: str
    dimension: int
    metric: Literal["cosine", "l2", "ip"]
    created_at: datetime
    embedding_state: str
    resource_state: str
    index_state: str
    index_version_id: UUID
    index_label: str
    index_dimension: int
    searchable: bool
    is_default_profile: bool


class BuildFreshnessView(BaseModel):
    build_id: UUID
    build_code: str
    label: str
    strategy_id: str
    strategy_revision: str
    chunk_count: int
    state: str
    embedding_ready: bool
    dense_ready: bool
    current_ready: bool
    reason: str | None = None


class DocumentFreshnessView(BaseModel):
    current_source_version_id: UUID | None = None
    completed_stage: TargetStage | None = None
    document_id: UUID
    status: Literal[
        "CURRENT",
        "OUTDATED",
        "UPDATING",
        "PARTIAL",
        "FAILED",
        "NO_CHUNK_BUILD",
    ]
    default_profile: EmbeddingProfileView | None = None
    default_profile_error: str | None = None
    effective_build_count: int
    covered_build_count: int
    missing_embedding_count: int
    milvus_not_ready_count: int
    required_kb_count: int
    last_updated_at: datetime | None = None
    latest_refresh_run_number: int | None = None
    latest_refresh_state: str | None = None
    latest_refresh_error: str | None = None
    active_refresh_run_number: int | None = None
    builds: list[BuildFreshnessView] = Field(default_factory=list)


class DocumentRetrievalOptionsResponse(BaseModel):
    document_id: UUID
    document_name: str
    current_source_version_id: UUID | None = None
    builds: list[ChunkBuildOptionView]
    default_profile: EmbeddingProfileView | None = None
    default_profile_error: str | None = None
    freshness: DocumentFreshnessView
    modes: list[str] = Field(default_factory=list)
    defaults: dict = Field(default_factory=dict)
    reranker: RerankerOptionView | None = None


class BuildEmbeddingsResponse(BaseModel):
    build_id: UUID
    build: dict[str, Any] | None = None
    items: list[EmbeddingOptionView]
    unavailable_count: int = 0


class _RetrievalParameters(BaseModel):
    query: str = Field(min_length=1, max_length=8000)
    top_k: int = Field(default=10, ge=1, le=100)
    top_n: int = Field(default=10, ge=1, le=100)
    rerank: bool | None = None
    mode: Literal["dense", "lexical", "hybrid"] = "dense"
    dense_top_k: int = Field(default=10, ge=1, le=100)
    lexical_top_k: int = Field(default=10, ge=1, le=100)
    fusion_top_k: int = Field(default=10, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    min_rerank_score: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_top_n(self):
        if self.query.strip() == "":
            raise ValueError("query must not be blank")
        field = "fusion_top_k" if self.mode == "hybrid" else self.mode + "_top_k"
        cap = field if field in self.model_fields_set else "top_k"
        if {"top_n", cap} <= self.model_fields_set and self.top_n > getattr(self, cap):
            raise ValueError("top_n must not exceed top_k")
        return self


class DocumentRetrievalSearchRequest(_RetrievalParameters):
    kb_id: UUID | None = None
    build_id: UUID
    embedding_id: UUID


class RetrievalResultItemView(BaseModel):
    rank: int
    score: float
    dense_rank: int | None = None
    source_kb_ids: list[UUID] = Field(default_factory=list)
    source_version_id: UUID | None = None
    markdown_id: UUID | None = None
    pages: list[int] = Field(default_factory=list)
    heading_path: list[str] = Field(default_factory=list)
    lexical_rank: int | None = None
    lexical_score: float | None = None
    lexical_projection_id: UUID | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None
    vector_score: float | None
    rerank_score: float | None = None
    document_id: UUID
    document_code: str
    document_name: str
    display_title: str | None = None
    chunk_id: UUID
    seq: int
    text: str
    build_id: UUID
    build_label: str
    build_strategy_id: str
    build_strategy_revision: str
    embedding_id: UUID
    embedding_label: str
    embedding_profile_key: str
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    index_version_id: UUID
    index_label: str
    index_state: str
    source_kbs: list[str] = Field(default_factory=list)


class DocumentRetrievalSearchResponse(BaseModel):
    document_id: UUID
    document_code: str
    document_name: str
    build_id: UUID
    embedding_profile: EmbeddingProfileView
    top_k: int
    top_n: int
    actual_mode: str = "dense"
    degraded_reason: str | None = None
    insufficient_evidence: bool = False
    diagnostics: dict = Field(default_factory=dict)
    unique_candidate_count: int
    items: list[RetrievalResultItemView]
    reranked: bool = False
    reranker_status: str = "not_needed"
    reranker_model: str | None = None
    reranker_error: str | None = None


class RetrievalCoverageView(BaseModel):
    selected_kb_count: int
    authorized_document_count: int
    with_embedding_document_count: int
    missing_embedding_document_count: int
    milvus_not_ready_document_count: int
    searchable_document_count: int
    no_chunk_build_document_count: int


class RetrievalConsoleKBView(BaseModel):
    id: UUID
    name: str
    visibility: str
    confidential: bool
    scope: str


class ChunkerOptionView(BaseModel):
    strategy_id: str
    display_name: str
    strategy_revision: str


class RetrievalConsoleOptionsResponse(BaseModel):
    knowledge_bases: list[RetrievalConsoleKBView]
    embedding_profiles: list[EmbeddingProfileView]
    default_profile_key: str | None = None
    default_profile_error: str | None = None
    chunkers: list[ChunkerOptionView]
    modes: list[str] = Field(default_factory=list)
    defaults: dict = Field(default_factory=dict)
    reranker: RerankerOptionView | None = None


class RetrievalConsoleCoverageRequest(BaseModel):
    kb_ids: list[UUID] = Field(min_length=1)
    profile_key: str = Field(min_length=1, max_length=128)
    chunker_id: str | None = Field(default=None, max_length=64)


class RetrievalConsoleCoverageResponse(BaseModel):
    profile: EmbeddingProfileView
    chunker_id: str | None = None
    coverage: RetrievalCoverageView


class RetrievalConsoleSearchRequest(_RetrievalParameters):
    diversify_documents: bool = Field(default=False, strict=True)
    kb_ids: list[UUID] = Field(min_length=1)
    profile_key: str = Field(min_length=1, max_length=128)
    chunker_id: str = Field(min_length=1, max_length=64)


class RetrievalConsoleSearchResponse(BaseModel):
    diversified: bool = False
    profile: EmbeddingProfileView
    chunker_id: str
    coverage: RetrievalCoverageView
    top_k: int
    top_n: int
    actual_mode: str = "dense"
    degraded_reason: str | None = None
    insufficient_evidence: bool = False
    diagnostics: dict = Field(default_factory=dict)
    unique_candidate_count: int
    items: list[RetrievalResultItemView]
    reranked: bool = False
    reranker_status: str = "not_needed"
    reranker_model: str | None = None
    reranker_error: str | None = None
    message: str | None = None


class EmbeddingRefreshResponse(BaseModel):
    action: Literal["embedding_refresh", "already_running", "already_current"]
    run: TaskRunSummary | None = None
    target_profile: EmbeddingProfileView | None = None
    missing_build_count: int = 0
    total_build_count: int = 0
    message: str | None = None
