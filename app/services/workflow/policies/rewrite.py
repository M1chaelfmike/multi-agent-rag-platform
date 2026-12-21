"""Plan logical queries without running retrieval or a model."""

from dataclasses import dataclass
from typing import Literal

from app.schemas.workflow import WorkflowConfig

from ._model import ModelOutput, OutputError


class RewriteOutput(ModelOutput):
    queries: list[str | None]


@dataclass(frozen=True)
class Query:
    id: str
    kind: Literal["original", "rewrite"]
    text: str


@dataclass(frozen=True)
class QueryPlan:
    original: str
    queries: tuple[Query, ...]
    duplicates: tuple[str, ...] = ()
    truncated: int = 0
    fallback_reason: str | None = None
    output_diagnostic: dict | None = None

    def rerank_query(self, query: Literal["original", "rewrite"] = "original") -> tuple[str, str | None]:
        if query == "rewrite":
            for query in self.queries:
                if query.kind == "rewrite":
                    return query.text, None
            return self.original, "rewrite_unavailable"
        return self.original, None


def plan_queries(original: str, raw: str | dict | None = None, *,
                 config: WorkflowConfig | None = None,
                 keep_original: bool = True, technical_failure: bool = False,
                 fallback_on_error: bool = True) -> QueryPlan:
    """keep_original applies only to multi. Access failures stop upstream."""
    if not isinstance(original, str) or not original.strip():
        raise ValueError("missing original query")
    config = config or WorkflowConfig()
    mode = config.rewrite_mode
    max_queries = config.max_queries
    first = Query("q1", "original", original)
    if mode == "disabled":
        return QueryPlan(original, (first,))

    reason = None
    diagnostic = None
    rewrites = []
    if technical_failure:
        reason = "technical_failure"
    else:
        try:
            items = RewriteOutput.parse(raw).queries
        except OutputError as exc:
            reason = "invalid_rewrite"
            diagnostic = exc.diagnostic
        else:
            rewrites = [item.strip() for item in items if item and item.strip()]
            if not rewrites:
                reason = "empty_rewrite"
    if reason:
        if not fallback_on_error:
            raise ValueError(reason)
        return QueryPlan(original, (first,), fallback_reason=reason, output_diagnostic=diagnostic)

    preserve = mode == "original_rewrite" or (mode == "multi" and keep_original)
    selected = [first] if preserve else []
    seen = {original.strip()} if preserve else set()
    duplicates = []
    truncated = 0
    capacity = max_queries if mode == "multi" else min(max_queries, len(selected) + 1)
    for text in rewrites:
        # Preserve case, internal whitespace and symbols in technical expressions.
        if text in seen:
            duplicates.append(text)
            continue
        seen.add(text)
        if len(selected) >= capacity:
            truncated += 1
            continue
        selected.append(Query(f"q{len(selected) + 1}", "rewrite", text))
    return QueryPlan(original, tuple(selected), tuple(duplicates), truncated)
