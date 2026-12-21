"""B2 owns scheduling and delivery. C2 processes one RAG step per invocation."""
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Any, Literal, Protocol
from uuid import UUID

from app.schemas.workflow import ChunkRange, Evidence, Snapshot
from .algorithms.context import Passage
from .algorithms.fusion import Candidate
from .policies.evaluation import Evaluation
from .policies.intent import Intent, Route
from .policies.verification import Verification

RagKey = Literal["rewrite", "retrieval", "rerank", "context", "evaluation", "generation", "verification"]


class Halt(Exception):
    """A public, constant error code. Provider and SQL messages never enter the journal."""


@dataclass(frozen=True)
class Scope:
    kb_ids: tuple[UUID, ...] = ()
    document_ids: tuple[UUID, ...] = ()
    resources: tuple[dict, ...] = ()
    candidates: tuple[str, ...] = ()
    clarification: str | None = None
    matches: tuple[dict, ...] = ()
    comparison: bool = False
    catalogue: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Request:
    question: str
    snapshot: Snapshot
    intent: Intent
    route: Route
    scope: Scope
    round_no: int
    previous: dict[str, Any]
    draft: str | None = None
    verification: Verification | None = None
    refs: tuple[int, ...] = ()
    answer_status: str | None = None
    degraded: bool = False


@dataclass(frozen=True)
class Step:
    # data is private in-process state. Only the safe projection is journaled.
    data: Any = None
    display: dict = field(default_factory=dict)
    resources: tuple[dict, ...] = ()
    degraded: str | None = None
    evidence: tuple[Evidence, ...] = ()
    evaluation: Evaluation | None = None
    draft: str | None = None
    verification: Verification | None = None
    answer_status: Literal["answer", "partial", "insufficient"] | None = None


class RagAdapter(Protocol):
    async def execute(self, key: RagKey, request: Request, runtime) -> Step: ...
    async def check_delivery(self, request: Request, runtime) -> None: ...


def bind_passage(passage: Passage, anchor: Evidence, candidates: list[Candidate]) -> Evidence:
    """Adapt C1 without changing its types. C1 currently clips only the right edge."""
    bound = passage.bind_evidence(anchor)
    parts = {p.key for p in passage.parts if p.hit_rank is not None}
    ranks = [hit.rank.model_copy(update={"index_version_id": hit.index_version_id})
             for candidate in candidates if candidate.key in parts
             for query in candidate.queries for hit in query.sources]
    ranges = [ChunkRange(chunk_id=p.key.chunk_id, start=0, end=p.end - p.begin, passage_start=p.begin,
                         notes_sha256=sha256("\n".join(p.notes).encode()).hexdigest() if p.notes else None)
              for p in passage.parts]
    provenance = bound.provenance.model_copy(update={
        "chunk_ranges": ranges, "ranks": ranks or bound.provenance.ranks})
    # Journal allocates the definitive number, which must agree with C1's preview.
    return bound.model_copy(update={"ref": None, "provenance": provenance})
