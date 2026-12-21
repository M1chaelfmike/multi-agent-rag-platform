"""Plan inclusive, zero-based ranges within a single authorized ChunkBuild."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from uuid import UUID

from app.schemas.workflow import ContextOptions


@dataclass(frozen=True, order=True)
class Scope:
    document_id: UUID
    source_version_id: UUID
    markdown_id: UUID
    build_id: UUID


@dataclass(frozen=True, order=True)
class ChunkKey:
    scope: Scope
    seq: int
    chunk_id: UUID

    def __post_init__(self):
        if type(self.seq) is not int or self.seq < 0:
            raise ValueError("invalid chunk sequence")


@dataclass(frozen=True)
class Window:
    scope: Scope
    first: int
    last: int
    # One-based input relevance positions survive sorting and merging.
    hits: tuple[tuple[int, ChunkKey], ...]

    @property
    def expanded(self) -> tuple[int, ...]:
        original = {key.seq for _, key in self.hits}
        return tuple(n for n in range(self.first, self.last + 1) if n not in original)


def plan_neighbors(hits: Iterable[ChunkKey], counts: Mapping[Scope, int],
                   options: ContextOptions | None = None) -> tuple[Window, ...]:
    """counts are verified build sizes, never inferred from the last retrieved hit."""
    options = options or ContextOptions()
    before = options.before if options.neighbors else 0
    after = options.after if options.neighbors else 0
    unique = dict.fromkeys(hits)
    positions = set()
    ids = set()
    result = []
    for rank, key in sorted(enumerate(unique, 1), key=lambda item: item[1]):
        size = counts.get(key.scope)
        if type(size) is not int or key.seq >= size:
            raise ValueError("missing build size or hit outside build")
        if (key.scope, key.seq) in positions or (key.scope, key.chunk_id) in ids:
            raise ValueError("inconsistent chunk identity")
        positions.add((key.scope, key.seq))
        ids.add((key.scope, key.chunk_id))
        first, last = max(0, key.seq - before), min(size - 1, key.seq + after)
        merged = ((rank, key),)
        if result and result[-1].scope == key.scope and first <= result[-1].last + 1:
            previous = result.pop()
            first, last = previous.first, max(last, previous.last)
            merged = previous.hits + merged
        result.append(Window(key.scope, first, last, merged))
    return tuple(result)
