"""Build citation-ready evidence from already authorized window reads.

Offsets are half-open Unicode code point offsets. The caller supplies a counter
for the selected Chat model and accounts for non-evidence prompt overhead.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from app.schemas.workflow import ContextOptions, Evidence, Provenance

from .neighbors import ChunkKey, Window

TokenCounter = Callable[[str], int]


def available_budget(options: ContextOptions, *, window_tokens: int | None = None,
                     system_tokens: int = 0, prompt_tokens: int = 0, question_tokens: int = 0,
                     output_tokens: int = 0, safety_tokens: int = 0) -> int:
    """With an unknown window, only the configured evidence cap is enforceable."""
    costs = (system_tokens, prompt_tokens, question_tokens, output_tokens, safety_tokens)
    if any(type(n) is not int or n < 0 for n in costs):
        raise ValueError("invalid token cost")
    if window_tokens is None:
        return options.budget
    if type(window_tokens) is not int or window_tokens < 0:
        raise ValueError("invalid model window")
    return min(options.budget, max(0, window_tokens - sum(costs)))


@dataclass(frozen=True)
class Chunk:
    key: ChunkKey
    text: str
    # Only set for a verified, exact slice of the source Markdown.
    start: int | None = None
    document_name: str | None = None
    heading_path: tuple[str, ...] = ()
    pages: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()
    navigation: bool = False
    appendix_start: int | None = None
    image: bool = False

    def __post_init__(self):
        if self.start is not None and (type(self.start) is not int or self.start < 0):
            raise ValueError("invalid source offset")
        if not self.text.strip():
            raise ValueError("empty chunk")


@dataclass(frozen=True)
class Part:
    key: ChunkKey
    hit_rank: int | None
    begin: int
    end: int
    source_start: int | None
    document_name: str | None
    heading_path: tuple[str, ...]
    pages: tuple[int, ...]
    notes: tuple[str, ...] = ()

    @property
    def source_end(self) -> int | None:
        if self.source_start is None:
            return None
        return self.source_start + self.end - self.begin


@dataclass(frozen=True)
class Passage:
    ref: int
    body: str
    parts: tuple[Part, ...]
    truncated: bool = False
    # Ephemeral arithmetic inputs, always backed by two complete cited parts.
    page_title: str | None = None
    page_card: str | None = None

    @property
    def label(self) -> str:
        return f"[{self.ref}]"

    @property
    def text(self) -> str:
        metadata = {}
        for part in self.parts:
            fields = [part.document_name, " / ".join(part.heading_path),
                      "p. " + ", ".join(map(str, part.pages)) if part.pages else None]
            line = " · ".join(value for value in fields if value)
            if line:
                metadata[line] = None
            for note in part.notes:
                metadata[note] = None
        return "\n".join((self.label, *metadata, self.body))

    @property
    def anchor(self) -> ChunkKey:
        hits = ((part.hit_rank, part.key) for part in self.parts if part.hit_rank is not None)
        return min(hits)[1]

    def bind_evidence(self, source: Evidence) -> Evidence:
        """Use the caller's authorized anchor and server IDs. Never synthesize a KB or index."""
        key = self.anchor
        scope = key.scope
        if (source.document_id != scope.document_id or source.source_version_id != scope.source_version_id
                or source.markdown_id != scope.markdown_id or source.build_id != scope.build_id
                or source.chunk_id != key.chunk_id or source.seq != key.seq):
            raise ValueError("evidence anchor mismatch")
        if source.ref is not None and source.ref != self.ref:
            raise ValueError("reference already assigned")
        return source.model_copy(update={"ref": self.ref, "provenance": self.provenance(source.provenance)})

    def provenance(self, base: Provenance | None = None) -> Provenance:
        """Attach selected chunks only. Keep Part ranges for exact excerpt replay."""
        return (base or Provenance()).model_copy(update={
            "merged_chunks": [part.key.chunk_id for part in self.parts],
            "hit_chunks": [part.key.chunk_id for part in self.parts if part.hit_rank is not None],
            "truncated": self.truncated,
        })


@dataclass(frozen=True)
class Omission:
    key: ChunkKey
    reason: str
    # First omitted character relative to the original chunk. Zero means fully dropped.
    offset: int = 0


@dataclass(frozen=True)
class Context:
    passages: tuple[Passage, ...]
    omissions: tuple[Omission, ...]
    budget: int
    tokens: int
    associations: frozenset[ChunkKey] = frozenset()

    @property
    def preview(self) -> str:
        return "\n\n".join(p.text for p in self.passages)

    @property
    def references(self) -> dict[int, Passage]:
        return {p.ref: p for p in self.passages}


def _merge(ref: int, chunks: list[Chunk], ranks: dict[ChunkKey, int]) -> Passage:
    body = ""
    parts = []
    previous = frontier = None
    for chunk in chunks:
        start = chunk.start
        if start is not None and previous is not None and start < previous:
            raise ValueError("source offsets out of order")
        if start is not None and frontier is not None and start <= frontier:
            begin = len(body) - (frontier - start)
            overlap = min(frontier - start, len(chunk.text))
            if body[begin:begin + overlap] != chunk.text[:overlap]:
                raise ValueError("inconsistent overlapping source spans")
            body += chunk.text[overlap:]
            frontier = max(frontier, start + len(chunk.text))
        else:
            if parts:
                if chunk.appendix_start is not None:
                    # Only consecutive slices of the same verified disclosure are contiguous.
                    prior = chunks[len(parts) - 1]
                    if (prior.appendix_start is None
                            or prior.appendix_start + len(prior.text) != chunk.appendix_start):
                        body += "\n[...]\n"
                elif chunks[len(parts) - 1].key.seq + 1 != chunk.key.seq:
                    body += "\n[...]\n"
                else:
                    body += "\n"
            begin = len(body)
            body += chunk.text
            frontier = None if start is None else start + len(chunk.text)
        previous = start
        parts.append(Part(chunk.key, ranks.get(chunk.key), begin, begin + len(chunk.text),
                          start, chunk.document_name, chunk.heading_path, chunk.pages, chunk.notes))
    return Passage(ref, body, tuple(parts))


def _read_plan(windows: list[Window], chunks: Iterable[Chunk]) -> dict[ChunkKey, Chunk]:
    rows = {}
    for chunk in chunks:
        position = (chunk.key.scope, chunk.key.seq)
        if position in rows and rows[position] != chunk:
            raise ValueError("conflicting chunk rows")
        rows[position] = chunk

    result = {}
    for window in windows:
        group = set()
        for seq in range(window.first, window.last + 1):
            row = rows.pop((window.scope, seq), None)
            if row is None:
                raise ValueError("incomplete expansion read")
            group.add(row.key)
            result[row.key] = row
        if len({key.chunk_id for key in group}) != len(group):
            raise ValueError("duplicate chunk identity")
        if any(key not in group for _, key in window.hits):
            raise ValueError("hit identity changed")
    if rows:
        raise ValueError("unexpected expansion rows")
    return result


def _render(selected: dict[ChunkKey, Chunk], rows: dict[ChunkKey, Chunk],
            ranks: dict[ChunkKey, int], relevance: bool, parents, pairs) -> tuple[Passage, ...]:
    # Never use the physical ordering of the generated appendix as a neighbor relation.
    groups: list[list[Chunk]] = []
    owner_groups = {}
    owners = set(parents.values())
    active = [(a, b) for a, b in pairs if selected.get(a.key) == a and selected.get(b.key) == b]
    previous = None
    for key in sorted(selected):
        if selected[key].appendix_start is not None:
            continue
        linked = previous is not None and any(
            a.key.scope == key.scope and a.key.seq <= previous.seq < key.seq <= b.key.seq
            for a, b in active)
        if (previous is None or previous.scope != key.scope or (previous.seq + 1 != key.seq and not linked)
                or len(selected[previous].text) < len(rows[previous].text)
                or (any(a.key == key for a, _ in active) and any(c.key in ranks for c in groups[-1]))
                or key in owners and any(c.key in owners for c in groups[-1])):
            groups.append([])
        groups[-1].append(selected[key])
        if key in owners:
            owner_groups[key] = groups[-1]
        previous = key

    for key in sorted((k for k in selected if selected[k].appendix_start is not None),
                      key=lambda k: (k.scope, selected[k].appendix_start)):
        parent = parents.get(key, key)
        if parent not in owner_groups:
            owner_groups[parent] = []
            groups.append(owner_groups[parent])
        owner_groups[parent].append(selected[key])
    if relevance:
        groups.sort(key=lambda group: min(ranks[c.key] for c in group if c.key in ranks))
    result = []
    for i, group in enumerate(groups, 1):
        passage = _merge(i, group, ranks)
        included = [(a, b) for a, b in active if a in group and b in group]
        if len(included) == 1:
            title, card = included[0]
            passage = replace(passage, page_title=title.text.splitlines()[0].lstrip("# ").strip(),
                              page_card="\n".join(card.notes) if card.image else card.text)
        result.append(passage)
    return tuple(result)


def _ordinary(rows, hits, options, pairs):
    """A neighbor walk stops at the appendix or the next independent image."""
    positions = {(k.scope, k.seq): k for k in rows}
    visible = set(hits)
    for key in hits:
        if rows[key].appendix_start is not None or not options.neighbors:
            continue
        paired = any(key.scope == a.key.scope and a.key.seq <= key.seq <= b.key.seq
                     for a, b in pairs)
        for direction, width in ((-1, options.before), (1, options.after)):
            for n in range(1, width + 1):
                k = positions.get((key.scope, key.seq + n * direction))
                if (k is None or rows[k].appendix_start is not None
                        or paired and rows[key].pages != rows[k].pages
                        or rows[key].image and rows[k].image):
                    break
                visible.add(k)
    return {k: row for k, row in rows.items() if k in visible}


def build_context(plan: Iterable[Window], chunks: Iterable[Chunk], count_tokens: TokenCounter,
                  options: ContextOptions | None = None, *, budget: int | None = None,
                  max_evidence: int | None = None, comparison: bool = False,
                  caption_groups: Iterable[tuple[Chunk, tuple[Chunk, ...]]] = (),
                  page_pairs: Iterable[tuple[Chunk, Chunk]] = (),
                  incomplete: Iterable[ChunkKey] = ()) -> Context:
    """Reserve ranked hits before expanding. Measure the actual numbered preview on every trial."""
    options = options or ContextOptions()
    if any(n is not None and (type(n) is not int or n < 0) for n in (budget, max_evidence)):
        raise ValueError("invalid context limit")
    limit = min(options.budget, budget) if budget is not None else options.budget
    windows = list(plan)
    rows = _read_plan(windows, chunks)
    ranks = {key: rank for window in windows for rank, key in window.hits}
    hits = sorted(ranks, key=ranks.get)
    # Verify the full read above. A navigation row is a boundary, including
    # on the all-fit path where expanding every neighbor would cross a gap.
    blocked = set()
    if any(row.navigation for row in rows.values()):
        if any(rows[key].navigation for key in hits):
            raise ValueError("navigation is not an evidence anchor")
        group = []
        previous = None
        for key in sorted(rows):
            if (rows[key].navigation or previous is None or previous.scope != key.scope
                    or previous.seq + 1 != key.seq):
                if not any(k in ranks for k in group):
                    blocked.update(group)
                group = []
            if rows[key].navigation:
                blocked.add(key)
            else:
                group.append(key)
            previous = key
        if not any(k in ranks for k in group):
            blocked.update(group)
        rows = {k: row for k, row in rows.items() if k not in blocked}
    groups = list(caption_groups)
    pairs = list(page_pairs)
    if pairs or any(c.image or c.appendix_start is not None for c in rows.values()):
        rows = _ordinary(rows, hits, options, pairs)
    positions = {(k.scope, k.seq): k for k in rows if rows[k].appendix_start is None}
    parents = {}
    pending = []
    for owner, fragments in groups:
        members = (*fragments, owner)
        rank = min(ranks[c.key] for c in members if c.key in ranks)
        pending.append((rank, members))
        for fragment in fragments:
            if fragment.key.scope != owner.key.scope or fragment.appendix_start is None:
                raise ValueError("invalid attachment scope")
            parents[fragment.key] = owner.key
        for c in members:
            rows[c.key] = c
    for title, card in pairs:
        members = (title, card)
        if (title.key.scope != card.key.scope or not title.key.seq < card.key.seq
                or len(title.pages) != 1 or title.pages != card.pages
                or not any(c.key in ranks for c in members)
                or any(c.navigation or c.appendix_start is not None or rows.get(c.key, c) != c
                       for c in members)):
            raise ValueError("invalid page association")
        rows.update((c.key, c) for c in members)
        pending.append((min(ranks[c.key] for c in members if c.key in ranks), members))
    associations = frozenset(c.key for _, group in pending for c in group if c.key not in ranks)
    capped = set()

    def render(selection: dict[ChunkKey, Chunk]) -> tuple[Passage, ...]:
        return _render(selection, rows, ranks, options.order == "relevance", parents, pairs)

    def measure(passages: tuple[Passage, ...]) -> int:
        value = count_tokens("\n\n".join(p.text for p in passages)) if passages else 0
        if type(value) is not int or value < 0:
            raise ValueError("invalid token count")
        return value

    def too_many(passages: tuple[Passage, ...]) -> bool:
        return max_evidence is not None and len(passages) > max_evidence

    selected = {k: rows[k] for k in hits}

    def offer(key: ChunkKey, *, prefix: bool, cap: int = limit) -> None:
        row = rows[key]
        full = render(selected | {key: row})
        if too_many(full):
            capped.add(key)
            return
        if measure(full) <= cap:
            selected[key] = row
            return
        if not prefix:
            return

        # Test complete previews, including renumbering. Only commit a measured,
        # nonblank prefix, even with a non-monotonic injected token counter.
        low = len(row.text) - len(row.text.lstrip()) + 1
        high = len(row.text) - 1
        while low <= high:
            middle = (low + high) // 2
            candidate = replace(row, text=row.text[:middle])
            trial = render(selected | {key: candidate})
            if not too_many(trial) and measure(trial) <= cap:
                selected[key] = candidate
                low = middle + 1
            else:
                high = middle - 1

    core = render(selected)
    core_cost = measure(core)
    # A bridge can combine several standalone hits into one allowed passage.
    # Check the all-full case before imposing a passage-count cutoff.
    all_fit = False
    if core_cost <= limit and len(rows) > len(hits):
        expanded = render(rows)
        all_fit = not too_many(expanded) and measure(expanded) <= limit
    if all_fit:
        selected = rows
    elif core_cost > limit or too_many(core):
        selected.clear()
        if comparison:
            # Reserve measured prefixes first, then redistribute unused space
            # in relevance order. Never insert text outside the ranked hits.
            first = {}
            for key in hits:
                first.setdefault(key.scope.document_id, key)
            for i, key in enumerate(first.values(), 1):
                offer(key, prefix=True, cap=limit * i // len(first))
        for key in hits:
            if selected.get(key) != rows[key]:
                offer(key, prefix=True)
    elif len(rows) > len(selected):
        # All ranked hits already fit. Prefer complete same-occurrence descriptions
        # over ordinary neighbors and never displace a core hit to make them fit.
        for _, members in sorted(pending, key=lambda item: item[0]):
            # Filling a gap can remove a separator. Price the complete group first.
            complete = selected | {c.key: c for c in members}
            trial = render(complete)
            if not too_many(trial) and measure(trial) <= limit:
                selected = complete
                continue
            for c in members:
                if c.key not in selected:
                    offer(c.key, prefix=c.appendix_start is not None)

        # Expand outwards from each hit. Never attach a detached neighbor, or
        # join a preceding prefix to a hit across its omitted suffix.
        for hit in hits:
            if rows[hit].appendix_start is not None:
                continue
            for distance in range(1, max(options.before, options.after) + 1):
                for delta in (-distance, distance):
                    if not -options.before <= delta <= options.after:
                        continue
                    key = positions.get((hit.scope, hit.seq + delta))
                    if key is None or key in selected or key in associations:
                        continue
                    inner = positions.get((hit.scope, key.seq + (1 if delta < 0 else -1)))
                    if inner in selected and selected[inner] == rows[inner]:
                        # A partial bridge would split the cited card from its ranked anchor.
                        bridge = any(a.key.scope == key.scope and a.key.seq < key.seq < b.key.seq
                                     for a, b in pairs)
                        offer(key, prefix=delta > 0 and not bridge)

    omissions = [Omission(k, "navigation") for k in sorted(blocked)]
    clipped = set()
    for key, row in rows.items():
        size = len(selected[key].text) if key in selected else 0
        if size < len(row.text):
            omissions.append(Omission(key, "count" if key in capped else "budget", size))
            if row.appendix_start is None and key not in associations:
                clipped.update((key.scope, key.seq + d) for d in (-1, 0, 1)
                               if (key.scope, key.seq + d) in positions)
            else:
                clipped.add((key.scope, key.seq))
    clipped.update((k.scope, k.seq) for k in incomplete)
    for _, members in pending:
        if any(selected.get(c.key) != c for c in members):
            clipped.update((c.key.scope, c.key.seq) for c in members)
    passages = tuple(replace(p, truncated=any((part.key.scope, part.key.seq) in clipped
                                              for part in p.parts)) for p in render(selected))
    used = measure(passages)
    if used > limit or too_many(passages):
        raise ValueError("final context exceeds limit")
    return Context(passages, tuple(omissions), limit, used, associations)
