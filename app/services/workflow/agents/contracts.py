"""Role inputs and outputs. Only the scheduler resolves handles to live resources."""
from dataclasses import dataclass
from unicodedata import normalize

from app.schemas.workflow import AgentRole, Evidence
from ..interfaces import Scope


def request_key(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


@dataclass(frozen=True)
class Task:
    task_id: str
    role: AgentRole
    goal: str
    scope: Scope
    depends_on: tuple[str, ...] = ()
    refs: tuple[int, ...] = ()
    previous_queries: tuple[str, ...] = ()


@dataclass(frozen=True)
class Card:
    """Only the host may attach a title verified against the same physical page."""
    title: str
    body: str
    page: int | None = None


@dataclass(frozen=True)
class Passage:
    ref: int
    text: str
    evidence: Evidence
    card: Card | None = None

    def for_model(self):
        row = dict(ref=self.ref, text=self.text)
        if self.card:
            row["page_title"] = self.card.title
        return row


@dataclass(frozen=True)
class Report:
    summary: str
    refs: tuple[int, ...] = ()
    gaps: tuple[str, ...] = ()
    tools: tuple[dict, ...] = ()

    @property
    def queries(self):
        return tuple(t["input"]["query"] for t in self.tools if t["name"] == "SEARCH")
