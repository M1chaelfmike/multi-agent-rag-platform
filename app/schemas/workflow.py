"""Version 1 business contract. No provider endpoints, credentials or actor overrides."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, model_validator

ChatKey = Literal["intent", "rewrite", "evaluation", "generation", "verification", "direct"]
# Prompt slots are independent of the graph. Correction reuses generation rounds.
AgentRole = Literal["orchestrator", "research", "analysis"]
PromptKey = Literal[ChatKey, "correction", "system", AgentRole]
NodeKey = Literal["intent", "route", "rewrite", "retrieval", "rerank", "context", "evaluation",
                  "generation", "verification", "system", "direct", "clarify", "unsupported", "insufficient"]
ExecutionKey = Literal[NodeKey, AgentRole]
RunStatus = Literal["queued", "running", "cancelling", "completed", "failed", "cancelled"]
Source = Literal["RAG", "LLM", "LLM_FALLBACK", "SYSTEM", "INSUFFICIENT_EVIDENCE"]
NodeStatus = Literal["running", "completed", "disabled", "skipped", "degraded", "failed", "cancelled"]
EventKind = Literal["run.queued", "run.started", "run.cancel_requested", "run.cancelled",
                    "run.completed", "run.failed", "node.started", "node.progress", "node.delta",
                    "node.retry", "node.completed", "node.disabled", "node.skipped", "node.degraded",
                    "node.failed", "node.cancelled"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ReasoningOptions(Contract):
    thinking: Literal["inherit", "enabled", "disabled", "provider_default"] = "inherit"
    reasoning_effort: Literal["inherit", "provider_default", "low", "high", "max"] = "inherit"


class ChatOptions(ReasoningOptions):
    _implicit_temperature: bool = PrivateAttr(default=False)
    model_id: UUID | None = None
    prompt: str | None = Field(None, min_length=1, max_length=16000)
    temperature: float | None = Field(None, ge=0, le=2)
    max_tokens: int | None = Field(None, ge=1, le=384000)
    streaming: bool | None = None


class Retrieval(Contract):
    mode: Literal["dense", "lexical", "hybrid"] = "hybrid"
    top_k: int = Field(20, ge=1, le=100)
    fusion: Literal["rrf", "union"] = "rrf"
    rrf_k: int = Field(60, ge=1, le=1000)
    hybrid_rrf_k: int = Field(60, ge=1, le=1000)
    candidate_limit: int = Field(50, ge=1, le=50)
    profile_key: str | None = Field(None, min_length=1, max_length=128)


class Rerank(Contract):
    enabled: bool = True
    model_id: UUID | None = None
    query: Literal["original", "rewrite"] = "original"
    top_n: int = Field(5, ge=1, le=50)
    threshold: float | None = None
    allow_degraded: bool = False


class ContextOptions(Contract):
    neighbors: bool = True
    before: int = Field(1, ge=0, le=3)
    after: int = Field(1, ge=0, le=3)
    budget: int = Field(8192, ge=1, le=384000)
    order: Literal["relevance", "document"] = "relevance"


class ConfigFields(ReasoningOptions):
    schema_version: Literal[1] = 1
    mode: Literal["workflow", "agents"] = "workflow"
    chat_model_id: UUID | None = None
    reranker_model_id: UUID | None = None
    nodes: dict[PromptKey, ChatOptions] = Field(default_factory=dict)
    rewrite_mode: Literal["disabled", "rewrite", "original_rewrite", "multi"] = "original_rewrite"
    max_queries: int = Field(3, ge=1, le=3)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    rerank: Rerank = Field(default_factory=Rerank)
    context: ContextOptions = Field(default_factory=ContextOptions)
    evaluation: Literal["rules", "llm", "hybrid", "generation"] = "hybrid"
    no_score: Literal["rules", "llm"] = "llm"
    strategy: Literal["strict_rag", "rag_first", "hybrid_knowledge"] = "rag_first"
    allow_fallback: bool = True
    streaming: bool = True
    semantic_verification: bool = True
    failure_policy: Literal["report_only", "self_correction", "reject"] = "self_correction"
    max_corrections: int = Field(1, ge=0, le=3)


class WorkflowConfig(ConfigFields):
    @model_validator(mode="after")
    def limits(self):
        if any(opt.streaming and key not in ("generation", "correction", "direct", "system")
               for key, opt in self.nodes.items()):
            raise ValueError("STRUCTURED_PROMPT_STREAMING_UNSUPPORTED")
        if self.rerank.top_n > self.retrieval.candidate_limit:
            raise ValueError("TOP_N_EXCEEDS_CANDIDATES")
        if self.rewrite_mode == "original_rewrite" and self.max_queries < 2:
            raise ValueError("ORIGINAL_REWRITE_NEEDS_TWO_QUERIES")
        if self.evaluation == "rules" and "no_score" not in self.model_fields_set:
            self.no_score = "rules"
        if self.evaluation == "rules" and self.no_score == "llm":
            raise ValueError("SEMANTIC_EVALUATION_DISABLED")
        return self


class Named(Contract):
    name: str = Field(min_length=1, max_length=120, pattern=r"\S")


class SchemeCreate(Named):
    description: str = Field("", max_length=2000)
    config: WorkflowConfig = Field(default_factory=WorkflowConfig)


class SchemeUpdate(SchemeCreate):
    row_version: int = Field(ge=1)


class SchemeCopy(Named):
    row_version: int = Field(ge=1)


class Scheme(SchemeUpdate):
    scheme_id: UUID
    created_by: UUID
    updated_by: UUID
    created_name: str
    updated_name: str
    created_at: datetime
    updated_at: datetime


class SourceScope(Contract):
    kind: Literal["auto", "only_documents", "only_kb"]
    ids: list[UUID] = Field(default_factory=list)

    @model_validator(mode="after")
    def selection(self):
        if ((self.kind == "auto") != (not self.ids) or len(set(self.ids)) != len(self.ids)
                or self.kind == "only_documents" and len(self.ids) > 8):
            raise ValueError("INVALID_SOURCE_SCOPE")
        return self


class FrozenScope(SourceScope):
    labels: list[str]


class SourceOption(Contract):
    id: UUID
    title: str
    filename: str = ""
    kb_names: list[str] = Field(default_factory=list)
    description: str = ""
    keywords: list[str] = Field(default_factory=list)


class SourcePage(Contract):
    items: list[SourceOption]
    total: int


class Trial(Contract):
    source_scope: SourceScope | None = None
    scheme_id: UUID | None = None
    expected_row_version: int | None = Field(None, ge=1)
    # Cross-field validation follows the merge with the saved scheme.
    overrides: ConfigFields = Field(default_factory=ConfigFields)

    @model_validator(mode="after")
    def version(self):
        if (self.scheme_id is None) != (self.expected_row_version is None):
            raise ValueError("SCHEME_AND_VERSION_REQUIRED_TOGETHER")
        return self


class RunCreate(Trial):
    question: str = Field(min_length=1, max_length=16000, pattern=r"\S")


GraphVersion = Literal["s8.1", "s8.1-f", "s8.2"]
CURRENT_GRAPH: GraphVersion = "s8.1-f"


class RunReceipt(Contract):
    run_id: UUID
    status: RunStatus
    last_seq: int
    graph_version: GraphVersion = CURRENT_GRAPH


class Event(Contract):
    run_id: UUID
    seq: int
    kind: EventKind
    execution_id: UUID | None
    node_key: ExecutionKey | None
    round_no: int | None
    created_at: datetime
    payload: dict[str, JsonValue]


class Rank(Contract):
    query_id: str = Field(min_length=1, max_length=64)
    space: str = Field(max_length=128)
    rank: int = Field(ge=1)
    dense_rank: int | None = None
    lexical_rank: int | None = None
    dense_score: float | None = None
    lexical_score: float | None = None
    rrf_score: float | None = None
    lexical_projection_id: UUID | None = None
    embedding_id: UUID | None = None
    index_version_id: UUID | None = None


class ChunkRange(Contract):
    """Zero-based Unicode code points [start,end) in the original unnormalized Chunk.text."""
    chunk_id: UUID
    start: int = Field(strict=True, ge=0)
    end: int = Field(strict=True, gt=0)
    passage_start: int | None = Field(None, strict=True, ge=0, description="Offset in Passage.body, excluding labels and metadata")
    notes_sha256: str | None = Field(None, pattern="^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def nonempty(self):
        if self.start >= self.end:
            raise ValueError("EMPTY_CHUNK_RANGE")
        return self


class Provenance(Contract):
    chunk_ranges: list[ChunkRange] = Field(default_factory=list)
    ranks: list[Rank] = Field(default_factory=list)
    merged_chunks: list[UUID] = Field(default_factory=list)
    hit_chunks: list[UUID] = Field(default_factory=list)
    fusion_rank: int | None = None
    fusion_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None
    truncated: bool = False


class Evidence(Contract):
    evidence_id: UUID
    ref: int | None = Field(None, strict=True, ge=1, le=2147483647)
    document_id: UUID
    source_version_id: UUID
    markdown_id: UUID
    build_id: UUID
    chunk_id: UUID
    seq: int = Field(ge=0)
    index_version_id: UUID
    kb_ids: list[UUID] = Field(min_length=1)
    provenance: Provenance


class Snapshot(Contract):
    source_scope: FrozenScope | None = None
    graph_version: GraphVersion
    config: WorkflowConfig
    requested_generation: dict[str, JsonValue] | None = None
    prompt_ids: dict[PromptKey, str]
    bindings: dict[Literal[PromptKey, "rerank"], dict[str, JsonValue]]
    scheme_name: str | None
    row_version: int | None
    retrieval_revision: int
    allowed_modes: list[str]
    embedding_profiles: list[dict[str, JsonValue]]


class Preflight(Contract):
    valid: bool
    errors: list[dict[str, str]]
    snapshot: Snapshot


class Capabilities(Contract):
    graph_version: GraphVersion
    default_chat_model_id: UUID | None = None
    executor_available: bool
    defaults: WorkflowConfig
    modes: list[str]
    nodes: list[ExecutionKey]
    events: list[EventKind]
    variables: dict[PromptKey, list[str]]
    prompt_ids: dict[PromptKey, str]
    prompts: dict[PromptKey, str]
    inherits: dict[PromptKey, ChatKey]
    generation_defaults: dict[PromptKey, tuple[float | None, int | None]]
    models: list[dict[str, object]]
    profiles: list[dict[str, JsonValue]]


class Usage(Contract):
    attempts: int
    logical_calls: int
    missing_usage: int
    input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    retry_count: int | None


class RunSummary(Contract):
    graph_version: GraphVersion | None = None
    run_id: UUID
    actor_id: UUID
    scheme_id: UUID | None
    status: RunStatus
    source: Source | None
    error_code: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    cancel_requested_at: datetime | None
    last_seq: int
    pruned_through: int
    details_available: bool


class RunDetail(RunSummary):
    question: str | None
    snapshot: Snapshot | None
    result: JsonValue
    usage: Usage


class AgentMeta(Contract):
    task_id: str
    plan_version: int
    parent_id: str | None
    depends_on: list[str]
    goal: str
    refs: list[int]
    documents: list[str]


class NodeExecution(Contract):
    agent: AgentMeta | None = None
    execution_id: UUID
    node_key: ExecutionKey
    round_no: int
    status: NodeStatus
    reason: str | None
    started_at: datetime
    finished_at: datetime | None
    elapsed_ms: int | None


class NodeDetail(NodeExecution):
    inputs: JsonValue
    outputs: JsonValue
    calls: list[dict[str, object]]
    usage: Usage


class Citation(Evidence):
    document_name: str | None = None
    display_title: str | None = None
    kb_names: list[str] = Field(default_factory=list)
    run_id: UUID
    ref: int = Field(strict=True, ge=1, le=2147483647)
    chunks: list[dict[str, object]]
