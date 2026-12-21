"""Rank fusion after V5 per-space search (including any Dense/Lexical hybrid RRF)."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum
from uuid import UUID

from app.schemas.workflow import Provenance, Rank, Retrieval

from .neighbors import ChunkKey, Scope


@dataclass(frozen=True)
class Hit:
    key: ChunkKey
    rank: Rank
    index_version_id: UUID
    kb_ids: tuple[UUID, ...]

    @classmethod
    def from_item(cls, item: Mapping, *, query_id: str, space: str) -> "Hit":
        """Adapt a V5 RetrievalExecution.search item before global reranking."""
        scope = Scope(*(UUID(str(item[k])) for k in (
            "document_id", "source_version_id", "markdown_id", "build_id")))
        key = ChunkKey(scope, item["seq"], UUID(str(item["chunk_id"])))
        rank = Rank(query_id=query_id, space=space, rank=item["rank"], index_version_id=item["index_version_id"],
                    dense_score=item.get("vector_score"), **{
                        name: item.get(name) for name in ("dense_rank", "lexical_rank", "lexical_score",
                                                         "rrf_score", "lexical_projection_id", "embedding_id")
                    })
        return cls(key, rank, UUID(str(item["index_version_id"])),
                   tuple(UUID(str(k)) for k in item["source_kb_ids"]))


@dataclass(frozen=True)
class QueryHit:
    query_id: str
    key: ChunkKey
    rank: int
    space_score: float | None
    sources: tuple[Hit, ...]


@dataclass(frozen=True)
class Candidate:
    key: ChunkKey
    rank: int
    score: float | None
    queries: tuple[QueryHit, ...]

    def provenance(self) -> Provenance:
        return Provenance(ranks=[hit.rank for query in self.queries for hit in query.sources],
                          fusion_rank=self.rank, fusion_score=self.score)


@dataclass(frozen=True)
class Fusion:
    per_query: dict[str, tuple[QueryHit, ...]]
    candidates: tuple[Candidate, ...]
    space_k: int
    query_k: int | None


def first_per_document(rows, document_id):
    """Reserve each document's best real hit, retaining stable order within both groups."""
    seen, first, rest = set(), [], []
    for row in rows:
        doc = document_id(row)
        (rest if doc in seen else first).append(row)
        seen.add(doc)
    return first + rest


def _combine(lanes, k: int | None, limit: int, comparison=False):
    """Each lane maps a candidate to its best hit. Ties follow round-robin encounter order."""
    grouped = defaultdict(list)
    ordered = sorted((hit.rank.rank if isinstance(hit, Hit) else hit.rank, lane, key, hit)
                     for lane, hits in enumerate(lanes) for key, hit in hits.items())
    for rank, _, key, hit in ordered:
        grouped[key].append((rank, hit))
    scores = {key: fsum(1 / (k + rank) for rank, _ in entries) if k is not None else None
              for key, entries in grouped.items()}
    keys = list(grouped)
    if k is not None:
        keys.sort(key=lambda key: -scores[key])
    if comparison:
        keys = first_per_document(keys, lambda key: key.scope.document_id)
    for rank, key in enumerate(keys[:limit], 1):
        yield key, rank, scores[key], tuple(hit for _, hit in grouped[key])


def fuse_queries(hits: Iterable[Hit], options: Retrieval | None = None, *,
                 space_k: int = 60, query_ids: Iterable[str] = (),
                 comparison: bool = False, preferred: Iterable[str] = ()) -> Fusion:
    """Specify query_ids in planned order to retain empty queries. Supply spaces in stable order.

    Space RRF produces a top_k list per logical query. Only those lists participate
    in cross-query RRF or Union. hybrid_rrf_k belongs to upstream V5 search.
    """
    options = options or Retrieval()
    if type(space_k) is not int or space_k < 1:
        raise ValueError("space_k must be positive")
    queries = {name: {} for name in query_ids}
    identities = {}
    positions = {}
    for hit in hits:
        key = hit.key
        if (identities.setdefault((key.scope, key.chunk_id), key.seq) != key.seq
                or positions.setdefault((key.scope, key.seq), key.chunk_id) != key.chunk_id):
            raise ValueError("inconsistent chunk identity")
        lane = queries.setdefault(hit.rank.query_id, {}).setdefault(hit.rank.space, {})
        if key not in lane or hit.rank.rank < lane[key].rank.rank:
            lane[key] = hit

    per_query = {}
    for name, spaces in queries.items():
        k = space_k if len(spaces) > 1 else None
        per_query[name] = tuple(QueryHit(name, *row)
                                for row in _combine(spaces.values(), k, options.top_k, comparison))
    query_k = options.rrf_k if options.fusion == "rrf" else None
    lanes = [{hit.key: hit for hit in items} for items in per_query.values()]
    pool = [Candidate(*row) for row in _combine(lanes, query_k, sum(map(len, lanes)))]
    if comparison:
        pool = first_per_document(pool, lambda c: c.key.scope.document_id)
    elif preferred:
        # One lift per matched document, at most two places. Preserve the strongest
        # body hit and the entire candidate set even for misleading descriptions.
        remaining = set(preferred)
        previous = 0
        for i, item in enumerate(pool[:options.candidate_limit]):
            doc = str(item.key.scope.document_id)
            if doc in remaining:
                remaining.remove(doc)
                if i:
                    previous = max(previous + 1, i - 2)
                    pool.insert(previous, pool.pop(i))
    return Fusion(per_query, tuple(pool[:options.candidate_limit]), space_k, query_k)
