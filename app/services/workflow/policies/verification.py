"""Local checks and bounded decisions. The caller enforces access and version checks."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, model_validator

from app.schemas.workflow import WorkflowConfig

from ._model import Block, ModelOutput, OutputError, Ref, Text, checked_refs

Status = Literal["passed", "failed", "not_run", "not_applicable"]


class Finding(ModelOutput):
    code: Literal["faithfulness", "citation", "relevance", "completeness", "numeric", "consistency"]
    detail: Text
    refs: list[Ref] = Field(default_factory=list)


class SemanticCheck(ModelOutput):
    status: Literal["passed", "failed"]
    issues: list[Finding]

    @model_validator(mode="after")
    def check_verdict(self):
        if (self.status == "failed") != bool(self.issues):
            raise OutputError("VERDICT_INCONSISTENT", "status")
        return self


@dataclass(frozen=True)
class Issue:
    code: str
    detail: str
    refs: tuple[int, ...] = ()


def parse_verification(raw: str | dict, refs: Iterable[int]) -> tuple[Issue, ...]:
    """A valid passed verdict maps to an empty tuple. Reject invented references."""
    allowed = checked_refs(refs)
    issues = []
    for finding in SemanticCheck.parse(raw).issues:
        if not allowed.issuperset(finding.refs):
            raise OutputError("EVIDENCE_REF_UNKNOWN", "issues[].refs[]")
        issues.append(Issue(finding.code, finding.detail, tuple(sorted(set(finding.refs)))))
    return tuple(dict.fromkeys(issues))


# One decimal reference per pair of brackets. Reserve numeric labels for citations.
_MARKER = re.compile(r"[\[【［](?=[^\S\n]*(?:[+#−-]?\d|[\]】］]))[^\n\[\]【】［］]*[\]】］]?")
_REF = re.compile(r"\[([1-9][0-9]{0,9})\]")


def check_citations(draft: str, refs: Iterable[int], *, required: bool = True) -> tuple[Issue, ...]:
    allowed = checked_refs(refs)
    if not draft.strip():
        return (Issue("empty", "Answer is empty"),)
    issues = []
    found = False
    for marker in _MARKER.finditer(draft):
        match = _REF.fullmatch(marker.group())
        prefix = draft[max(0, marker.start() - 1):marker.start()]
        suffix = draft[marker.end():marker.end() + 1]
        if not match or prefix in {"[", "!", "\\"} or suffix in {"]", "(", ":"}:
            issues.append(Issue("invalid_citation", "Use a positive reference such as [1]"))
            continue
        found = True
        ref = int(match[1])
        if ref not in allowed:
            issues.append(Issue("unknown_reference", "Outside the current evidence set", (ref,)))
    if required and not found:
        issues.append(Issue("missing_citation", "Cite supporting evidence"))
    return tuple(dict.fromkeys(issues))


@dataclass(frozen=True)
class Verification:
    next_step: Literal["assess", "accept", "correct", "report", "reject", "stop"]
    basic: Status
    semantic: Status
    round_no: int
    issues: tuple[Issue, ...] = ()
    reason: str | None = None


def cited_refs(draft: str) -> list[int]:
    """Use only after check_citations validated all markers."""
    return list(dict.fromkeys(int(m[1]) for m in _REF.finditer(draft)))


def verify(draft: str, refs: Iterable[int], *, config: WorkflowConfig | None = None, refusal: bool = False,
           round_no: int = 1, semantic: str | dict | None = None, rag: bool = True,
           blocked: Block | None = None) -> Verification:
    """One-based generation round. For 'assess', supply P05 output on the same round.

    'accept' covers applicable local checks only. Callers must still gate delivery.
    'correct' consumes one business correction. Technical retries do not advance round_no.
    """
    config = config or WorkflowConfig()
    if type(round_no) is not int or not 1 <= round_no <= 1 + config.max_corrections:
        raise ValueError("invalid generation round")
    if blocked is not None:
        return Verification("stop", "not_run", "not_run", round_no, reason=blocked)
    allowed = checked_refs(refs)
    if rag and not allowed:
        return Verification("stop", "failed", "not_run", round_no, reason="missing_context")
    issues = check_citations(draft, allowed if rag else (), required=rag and not refusal)
    basic = "failed" if issues else "passed" if rag else "not_applicable"
    status = "not_run" if rag else "not_applicable"
    if rag and config.semantic_verification:
        if semantic is not None:
            findings = parse_verification(semantic, allowed)
            status = "failed" if findings else "passed"
            issues += findings
        elif not issues:
            return Verification("assess", basic, status, round_no)
    if not issues:
        return Verification("accept", basic, status, round_no)
    if config.failure_policy == "report_only":
        return Verification("report", basic, status, round_no, issues)
    if config.failure_policy == "self_correction" and rag:
        if round_no <= config.max_corrections:
            return Verification("correct", basic, status, round_no, issues)
        return Verification("reject", basic, status, round_no, issues, "correction_limit")
    return Verification("reject", basic, status, round_no, issues)
