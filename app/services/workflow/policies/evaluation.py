"""Evaluate final context by server reference number, never by rank or content hash."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

from pydantic import Field, model_validator

from app.schemas.workflow import Source, WorkflowConfig

from ._model import Block, ModelOutput, OutputError, Ref, Text, checked_refs
from .intent import Route

Coverage = Literal["sufficient", "partial", "insufficient"]

# Diagnostic labels only. No extra field is accepted or removed.
_DESCRIPTION_LABELS = frozenset({"explanation", "reason", "rationale", "description", "notes", "summary"})


def _contains_object(value):
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            return True
        if isinstance(item, list):
            pending.extend(item)
    return False


class Assessment(ModelOutput):
    coverage: Coverage
    supporting_refs: list[Ref]
    missing: list[Text]
    conflicts: list[Text] = Field(default_factory=list)

    @classmethod
    def _extra_diagnostic(cls, raw):
        shapes = []
        count = 0
        matches = []
        nested = False
        for key, value in raw.items():
            if key in cls.model_fields:
                continue
            count += 1
            label = key if key in _DESCRIPTION_LABELS else None
            if label:
                matches.append(label)
            contains_object = _contains_object(value)
            nested |= contains_object
            if len(shapes) < 12:  # Bound log size even for very wide responses.
                kind = {str: "string", list: "array", dict: "object", bool: "boolean",
                        type(None): "null"}.get(type(value), "number")
                shapes.append(dict(label=label, type=kind, nested_object=contains_object,
                                   length=len(value) if isinstance(value, (str, list, dict)) else None))
        if not count:
            return {}
        return dict(normalization_code="P03_EXTRA_FIELDS", normalization_result="rejected",
                    extra_count=count, description_matches=matches, nested_object=nested,
                    extra_shapes=shapes, omitted_shapes=count - len(shapes))

    @model_validator(mode="after")
    def consistent(self):
        if self.coverage != "insufficient" and not self.supporting_refs:
            raise OutputError("COVERAGE_INCONSISTENT", "supporting_refs", rule="support_required")
        if self.coverage == "sufficient" and (self.missing or self.conflicts):
            raise OutputError("COVERAGE_INCONSISTENT", "coverage", rule="unresolved_gaps")
        if self.coverage != "sufficient" and not (self.missing or self.conflicts):
            raise OutputError("COVERAGE_INCONSISTENT", "coverage", rule="gap_required")
        return self


@dataclass(frozen=True)
class Evaluation:
    next_step: Literal["assess", "generate", "fallback", "insufficient", "stop"]
    reason: str
    coverage: Coverage | None = None
    supporting_refs: tuple[int, ...] = ()
    missing: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    score_state: Literal["available", "missing", "incomplete", "not_applicable"] = "not_applicable"
    allow_supplement: bool = False
    # With assessment deferred to P04, visibility does not imply semantic support.
    context_refs: tuple[int, ...] = ()

    @property
    def allowed_refs(self) -> tuple[int, ...]:
        return self.context_refs if self.reason == "assess_in_generation" else self.supporting_refs

    @property
    def source(self) -> Source | None:
        return {"generate": "RAG", "fallback": "LLM_FALLBACK",
                "insufficient": "INSUFFICIENT_EVIDENCE"}.get(self.next_step)


def _finite(value: float) -> bool:
    return type(value) in (float, int) and isfinite(value)


def evaluate(route: Route, evidence: Mapping[int, float | None], *,
             config: WorkflowConfig | None = None, higher_is_better: bool = True,
             blocked: Block | None = None, semantic: str | dict | None = None,
             rule_coverage: Coverage = "partial", gaps: tuple[str, ...] = ()) -> Evaluation:
    """After authorized resolution, pass ref -> optional rerank score (including unscored refs).

    For 'assess', run P03 and call again with the same inputs plus semantic output.
    rule_coverage is an independent server-side coverage check, never inferred from score.
    Signal failed services via blocked, never via an empty evidence mapping.
    """
    if blocked is not None or route.path == "stop":
        return Evaluation("stop", blocked or route.reason)
    if route.path not in {"rag", "select_then_rag"}:
        raise ValueError("not a retrieval path")
    config = config or WorkflowConfig()
    mode = config.evaluation
    threshold = config.rerank.threshold
    knowledge = config.strategy
    if rule_coverage not in get_args(Coverage):
        raise ValueError("invalid rule coverage")
    refs = checked_refs(evidence)
    scores = [s for s in evidence.values() if s is not None]
    if not all(_finite(s) for s in scores):
        raise ValueError("invalid score")
    restricted = route.source_limited or route.path == "select_then_rag" or knowledge == "strict_rag"
    insufficient = "fallback" if config.allow_fallback and not restricted else "insufficient"
    if not refs:
        return Evaluation(insufficient, "empty", "insufficient")

    score_state = "available" if len(scores) == len(refs) else "incomplete" if scores else "missing"
    eligible = tuple(ref for ref, score in evidence.items() if score is None or threshold is None
                     or (score >= threshold if higher_is_better else score <= threshold))
    if mode != "llm" and not eligible:
        return Evaluation(insufficient, "threshold", "insufficient", score_state=score_state)
    if mode == "generation":
        return Evaluation("generate", "assess_in_generation", score_state=score_state,
                          context_refs=tuple(evidence),
                          allow_supplement=knowledge == "hybrid_knowledge" and not restricted)

    conflicts = ()
    if mode == "llm" or (mode == "hybrid" and (scores or config.no_score == "llm")):
        if semantic is None:
            return Evaluation("assess", "semantic_required", score_state=score_state)
        assessment = Assessment.parse(semantic)
        support = tuple(dict.fromkeys(assessment.supporting_refs))
        if not refs.issuperset(support):
            raise OutputError("EVIDENCE_REF_UNKNOWN", "supporting_refs[]")
        coverage = assessment.coverage
        gaps = tuple(dict.fromkeys((*gaps, *assessment.missing)))
        conflicts = tuple(assessment.conflicts)
        reason = "semantic"
    else:
        reason = "rule" if scores else "no_score_rule"
        coverage = rule_coverage
        support = eligible if coverage != "insufficient" else ()

    if gaps and coverage == "sufficient":
        coverage = "partial"
    step = insufficient if coverage == "insufficient" else "generate"
    supplement = step == "generate" and knowledge == "hybrid_knowledge" and not restricted
    return Evaluation(step, reason, coverage, support, gaps, conflicts, score_state, supplement)
