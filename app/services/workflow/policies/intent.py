"""Extract names and filters only. Resolve them under the live principal in B2."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from pydantic import Field, field_validator, model_validator

from ._model import Block, ModelOutput, OutputError, Text

# Candidate selection is one fixed, read-only document lookup before scoped RAG.
ACTIONS = MappingProxyType({
    "general_chat": ("chat",),
    "system_help": ("help",),
    "kb_query": ("list", "count", "detail", "stats", "searchable_stats", "coverage", "documents"),
    "document_query": ("list", "count", "detail", "search", "status", "versions"),
    "task_query": ("list", "count", "status", "failed"),
    "model_query": ("list", "capabilities"),
    "rag_qa": ("answer", "select_documents"),
    "document_summary": ("summarize", "select_documents"),
    "document_compare": ("compare", "select_documents"),
    "clarification": ("clarify",),
    "unsupported": ("unsupported",),
})


class Intent(ModelOutput):
    intent: Text
    action: Text
    kb_names: list[Text] = Field(default_factory=list)
    document_names: list[Text] = Field(default_factory=list)
    keywords: list[Text] = Field(default_factory=list)
    time_range: Text | None = None
    sort_by: Literal["created_at", "updated_at", "name"] | None = None
    sort_order: Literal["asc", "desc"] | None = None
    limit: int | None = Field(default=None, ge=1, le=100)
    source: Literal["auto", "only_kb", "only_documents", "no_retrieval"] = "auto"
    clarification: list[Text] = Field(default_factory=list)

    @field_validator("kb_names", "document_names", "keywords", "clarification")
    @classmethod
    def distinct(cls, items: list[str]) -> list[str]:
        return list(dict.fromkeys(items))

    @model_validator(mode="after")
    def validate_pair(self):
        if self.action not in ACTIONS.get(self.intent, ()):
            raise OutputError("INTENT_ACTION_INVALID", "action")
        if self.sort_order and not self.sort_by:
            raise OutputError("OUTPUT_FIELD_MISSING", "sort_by")
        return self


def parse_intent(raw: str | dict) -> Intent:
    return Intent.parse(raw)


Path = Literal["rag", "direct", "system", "select_then_rag", "clarify", "unsupported", "stop"]


@dataclass(frozen=True)
class Route:
    path: Path
    reason: str
    source_limited: bool = False


def route(intent: Intent, *, blocked: Block | None = None, ambiguous: bool = False,
          target_resolved: bool = False, source_limited: bool = False) -> Route:
    """Server flags may tighten restrictions. Names still need authorized resolution."""
    if blocked is not None:
        return Route("stop", blocked, True)
    kind = intent.intent
    if kind == "unsupported":
        return Route("unsupported", kind)
    if ambiguous or kind == "clarification" or intent.clarification:
        return Route("clarify", "ambiguous" if ambiguous else "missing_information")
    if not target_resolved and intent.source == "only_kb" and not intent.kb_names:
        return Route("clarify", "missing_kb", True)
    if kind in {"kb_query", "document_query", "task_query", "model_query"}:
        if not target_resolved:
            if intent.source == "only_documents" and not intent.document_names:
                return Route("clarify", "missing_document", True)
            if kind == "kb_query" and intent.action in {"detail", "documents"} and not intent.kb_names:
                return Route("clarify", "missing_kb", True)
            if (kind == "document_query" and intent.action in {"detail", "versions", "status"}
                    and not intent.document_names):
                return Route("clarify", "missing_document", True)
        return Route("system", intent.action, True)

    selection = intent.action == "select_documents"
    documents = kind in {"document_summary", "document_compare"} or intent.source == "only_documents"
    limited = bool(source_limited or target_resolved or selection or documents or
                   intent.kb_names or intent.document_names or intent.source == "only_kb")
    if intent.source == "no_retrieval":
        return Route("clarify", "source_conflict", True) if limited else Route("direct", "opt_out")
    if selection:
        return Route("select_then_rag", intent.action, True)
    if not target_resolved:
        required = 2 if kind == "document_compare" else 1
        if documents and len(intent.document_names) < required:
            return Route("clarify", "missing_document", True)
    if kind in {"general_chat", "system_help"} and not limited:
        return Route("direct", kind)
    return Route("rag", kind, limited)
