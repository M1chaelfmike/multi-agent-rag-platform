"""03 and 04. Reuse V5 plans and the search engine without its optional rerank."""

from asyncio import Lock
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from math import isfinite
import re

from sqlalchemy import text

from app.services import model_egress, model_registry, retrieval_configuration
from app.services.document_management import retrieval_chunkers
from app.services.document_retrieval import _check_params
from app.services.embedding_profile import load_embedding_profile_catalog
from app.services.infrastructure_clients import active_infrastructure
from app.services.infrastructure_configuration import operation
from app.services.retrieval_console import RetrievalConsoleService
from app.services.retrieval_execution import ConsolePlan, RetrievalExecution, require_unchanged
from app.services.retrieval_runtime import default_query_embedding_transport

from ..algorithms.fusion import Candidate, Fusion, Hit, first_per_document, fuse_queries
from ..algorithms.neighbors import ChunkKey
from ..interfaces import Step
from ..page_cards import _fold, _mentioned
from ..matching import rank_documents
from ..policies.rewrite import QueryPlan
from .runtime import NodeContext, NodeError, admitted, technical


class _Lane(RetrievalExecution):
    """Preserve V5's verified rerank projection without exposing it on the console API."""

    def __init__(self, service, plan, recheck, ctx):
        super().__init__(service, plan, recheck)
        self.comparison = ctx.comparison
        self.vectors = ctx.query_vectors

    async def query_vector(self, profile, cleaned):
        # Each Run shares only validated vectors. Every caller still passes
        # check_query and the resource rechecks, including concurrent Research.
        lock, cached = self.vectors.setdefault((profile.key, cleaned), (Lock(), []))
        async with lock:
            if cached and cached[0] == profile:
                return cached[1]
            vector = await super().query_vector(profile, cleaned)
            cached[:] = [profile, vector]
            return vector

    def candidate_pool(self, ordered, limit):
        if self.comparison:
            ordered = first_per_document(ordered, lambda row: row.document.document_id)
        return ordered[:limit]

    async def check_delivery(self, candidates):
        await super().check_delivery(candidates)
        self.inputs = {item.chunk_id: item.retrieval_input for item in candidates}


@dataclass(frozen=True)
class Search:
    queries: QueryPlan
    plans: tuple[ConsolePlan, ...]
    fusion: Fusion
    inputs: dict[ChunkKey, str]
    degraded: tuple[str, ...]


@dataclass(frozen=True)
class Ranked:
    search: Search
    selected: tuple[Candidate, ...]
    scores: dict[ChunkKey, float]
    applied: bool
    phrase_priority: ChunkKey | None = None
    topic_hits: tuple[ChunkKey, ...] = ()


def rank_trace(ranked: Ranked) -> list[dict]:
    """Research journal only. The authorized fusion pool is capped before reranking."""
    raw = {key: i for i, key in enumerate(ranked.scores, 1)}
    selected = {c.key: i for i, c in enumerate(ranked.selected, 1)}
    fields = {"query_id", "space", "rank", "dense_rank", "dense_score",
              "lexical_rank", "lexical_score", "rrf_score"}
    return [dict(chunk_id=str(c.key.chunk_id), seq=c.key.seq,
                 fusion_rank=c.rank, fusion_score=c.score,
                 ranks=[h.rank.model_dump(include=fields, exclude_none=True)
                        for q in c.queries for h in q.sources],
                 rerank_rank=raw.get(c.key), rerank_score=ranked.scores.get(c.key),
                 topic_hit=c.key in ranked.topic_hits, selected_rank=selected.get(c.key), phrase_priority=c.key == ranked.phrase_priority)
            for c in ranked.search.fusion.candidates]


def _topics(search, ordered, limit):
    """Cover distinct literal headings on compound requests within the reranked pool.

    Use only the first line of the verified projection, require lexical support,
    and keep the strongest rerank hit. Avoid filling all slots with one section.
    """
    if limit < 2 or len({item.key.scope for item in ordered}) != 1:
        return ()
    question = search.queries.original
    requested = search.queries.queries[0].text
    unique = {}
    for item in ordered:
        first = search.inputs[item.key].partition("\n")[0].strip().lstrip("#").strip()
        if not 3 <= len(first) <= 96 or not _mentioned(first, question):
            continue
        if not any(h.rank.lexical_rank for q in item.queries for h in q.sources):
            continue
        unique.setdefault(_fold(first), (item.key, _mentioned(first, requested)))
    # Multiple original subjects, or one explicitly targeted by this narrower query.
    if len(unique) < 2 and (not unique or not next(iter(unique.values()))[1]):
        return ()
    matches = sorted(unique.values(), key=lambda row: not row[1])
    return tuple(key for key, _ in matches[:limit - 1])


def _research_priority(search: Search, selected) -> ChunkKey | None:
    """Reserve first read for one exact user phrase in a targeted SEARCH.

    Whole-question reranking can otherwise fill a limited context with earlier
    subtasks. Require independent lexical support within the same cut.
    """
    if len(selected) < 2 or len(search.queries.queries) != 1:
        return None
    question = search.queries.original.casefold()
    query = search.queries.queries[0].text.casefold()
    phrases = re.findall(r"(?<![a-z0-9_-])[a-z][a-z0-9_-]*(?: +[a-z][a-z0-9_-]*)+", question)
    for phrase in phrases:
        if not 8 <= len(phrase) <= 96 or phrase not in query:
            continue
        pattern = re.compile(r"(?<![a-z0-9_-])" + re.escape(phrase) + r"(?![a-z0-9_-])")
        if not pattern.search(query):
            continue
        for candidate in selected:
            if (any(h.rank.lexical_rank is not None and h.rank.lexical_rank <= len(selected)
                    for q in candidate.queries for h in q.sources)
                    and pattern.search(search.inputs[candidate.key].casefold())):
                return candidate.key if candidate != selected[0] else None
    return None


@asynccontextmanager
async def adapter(mode):
    if mode == "lexical":
        yield None
        return
    from app.services.dense_milvus import MilvusDense

    async with operation(("milvus",), verify=True):
        current = active_infrastructure.get()
        if current is None:
            raise NodeError("MILVUS_CONTEXT_REQUIRED")
        client = MilvusDense.from_operation(current)
        try:
            yield client
        finally:
            client.close()


async def _plans(ctx: NodeContext, service: RetrievalConsoleService) -> tuple[ConsolePlan, ...]:
    """Inside an authenticated transaction. Narrow before search, never post-filter top K."""
    snapshot = ctx.snapshot
    options = snapshot.config.retrieval
    revision, policy = await retrieval_configuration.load(service.db)
    if (revision != snapshot.retrieval_revision or options.mode not in snapshot.allowed_modes
            or options.mode not in policy.modes):
        raise NodeError("RETRIEVAL_POLICY_CHANGED")
    if not ctx.kb_ids or not ctx.document_ids:
        raise NodeError("WORKFLOW_SCOPE_REQUIRED")
    catalog = await load_embedding_profile_catalog(service.db)
    names = {item.strategy_id: item.display_name for item in retrieval_chunkers()}
    allowed = {(item["kb_id"], item["document_id"]) for item in ctx.resources}
    groups = []
    for frozen in snapshot.embedding_profiles:
        key = frozen["profile_key"]
        if options.profile_key and key != options.profile_key:
            continue
        profile = catalog.find(key)
        if profile is None or profile.public() != frozen:
            raise NodeError("EMBEDDING_PROFILE_CHANGED")
        plan = await service._plan(selected_kb_ids=list(ctx.kb_ids), profile=profile,
                                   chunker_id=None, strategy_names=names)
        resources = tuple(r for r in plan.resources
                          if r.document.document_id in ctx.document_ids)
        if not resources:
            continue
        for r in resources:
            if not r.binding_kb_ids or any((kb, r.document.document_id) not in allowed for kb in r.binding_kb_ids):
                raise NodeError("RETRIEVAL_SCOPE_CHANGED")
            if (r.index_state != "current" or not r.build.is_effective
                    or r.build.source_version_id != r.document.source_version_id
                    or r.build.document_id != r.document.document_id
                    or not r.artifact.profile.vector_space.compatible_with(profile.vector_space)):
                raise NodeError("RETRIEVAL_RESOURCE_CHANGED")
        groups.append(replace(plan, resources=resources))
    found = {r.document.document_id for plan in groups for r in plan.resources}
    if not found or (ctx.explicit_documents and not set(ctx.document_ids).issubset(found)):
        raise NodeError("RETRIEVAL_SCOPE_UNAVAILABLE")
    return tuple(groups)


async def refresh(ctx, plans, *, projections=()):
    await ctx.checkpoint()
    async with ctx.api.transaction():
        current = await _plans(ctx, RetrievalConsoleService(ctx.api))
        require_unchanged([r for p in plans for r in p.resources],
                          [r for p in current for r in p.resources])
        if projections:
            count = await ctx.api.db.scalar(text("""
                SELECT count(*) FROM v5_lexical_projections
                WHERE published AND projection_id=ANY(CAST(:ids AS uuid[]))
            """), {"ids": list(projections)})
            if count != len(projections):
                raise NodeError("LEXICAL_NOT_PUBLISHED")
        return any(p.confidential for p in (*plans, *current))


async def recheck(ctx, search: Search):
    projections = {h.rank.lexical_projection_id for c in search.fusion.candidates
                   for q in c.queries for h in q.sources if h.rank.lexical_projection_id}
    if (search.queries.original != ctx.question or any(
            p.selected_kb_ids != ctx.kb_ids for p in search.plans)):
        raise NodeError("RETRIEVAL_SCOPE_CHANGED")
    return await refresh(ctx, search.plans, projections=projections)


async def retrieve(ctx: NodeContext, queries: QueryPlan) -> Step:
    await ctx.checkpoint()
    options = ctx.config.retrieval
    service = RetrievalConsoleService(ctx.api, transport=await default_query_embedding_transport())
    async with ctx.api.transaction():
        plans = await _plans(ctx, service)
    hits, inputs, lanes, degraded = [], {}, [], []

    async def revalidate():
        await refresh(ctx, plans)

    async with adapter(options.mode) as client:
        service.adapter = client
        for query in queries.queries:
            cleaned = _check_params(query.text, options.top_k, options.top_k)
            for plan in plans:
                private = await refresh(ctx, plans)
                engine = _Lane(service, plan, revalidate, ctx)
                with model_egress.content_scope(private, await ctx.restriction()), await ctx.call():
                    await ctx.checkpoint()
                    result = await engine.search(
                        cleaned, options.top_k, options.top_k, False, mode=options.mode,
                        rrf_k=options.hybrid_rrf_k, allowed_modes=tuple(ctx.snapshot.allowed_modes))
                await ctx.checkpoint()
                if result["degraded_reason"]:
                    degraded.append(result["degraded_reason"])
                space = plan.profile.key
                lanes.append(dict(query=query.id, space=space, mode=result["actual_mode"],
                                  count=len(result["items"]), degraded=result["degraded_reason"]))
                for item in result["items"]:
                    hit = Hit.from_item(item, query_id=query.id, space=space)
                    hits.append(hit)
                    inputs[hit.key, space] = engine.inputs[hit.key.chunk_id]
    if not hits and degraded:
        raise NodeError("DEGRADED_RETRIEVAL_EMPTY")
    allowed = {str(doc) for doc in ctx.document_ids}
    matches = tuple(m for m in ctx.matches if m["document_id"] in allowed)
    explicit = any({"selected", "exact"}.intersection(m["fields"]) for m in matches)
    if ctx.catalogue and not explicit:
        try:
            rows = [r for r in ctx.catalogue if str(r["document_id"]) in allowed]
            matches = rank_documents(rows, [ctx.question, *(
                q.text for q in queries.queries if q.kind == "rewrite")])
        except (TypeError, ValueError):
            # Only optional local metadata matching can fail open here.
            matches = ()
    preferred = [] if explicit else [m["document_id"] for m in matches]
    fusion = fuse_queries(hits, options, query_ids=[q.id for q in queries.queries],
                          comparison=ctx.comparison, preferred=preferred)
    selected = {c.key: inputs[c.key, c.queries[0].sources[0].rank.space] for c in fusion.candidates}
    data = Search(queries, plans, fusion, selected, tuple(degraded))
    await recheck(ctx, data)
    recalled = {str(h.key.scope.document_id) for h in hits}
    pooled = {str(key.scope.document_id) for key in selected}
    return Step(resources=ctx.resources, data=data, degraded=degraded[0] if degraded else None, display=dict(
        lanes=lanes, space_k=fusion.space_k, query_k=fusion.query_k, comparison=ctx.comparison,
        matches=[dict(document_id=m["document_id"], title=m["title"], filename=m["filename"],
                      fields=m["fields"], hit=m["document_id"] in recalled,
                      selected=m["document_id"] in pooled) for m in matches],
        candidates=[dict(chunk_id=str(c.key.chunk_id), document_id=str(c.key.scope.document_id),
                         original_rank=c.rank, rank=rank, score=c.score,
                         queries=[dict(query=q.query_id, rank=q.rank, space_score=q.space_score,
                                       ranks=[h.rank.model_dump(mode="json") for h in q.sources])
                                  for q in c.queries]) for rank, c in enumerate(fusion.candidates, 1)]))


async def rerank(ctx: NodeContext, search: Search) -> Step:
    options = ctx.config.rerank
    pool = search.fusion.candidates
    query, reason = search.queries.rerank_query(options.query)
    private = await recheck(ctx, search)
    ordered, scores = pool, {}
    degraded = None
    if options.enabled and len(pool) > 1:
        async with admitted(ctx, "rerank") as model:
            docs = [search.inputs[c.key] for c in pool]
            with model_egress.content_scope(private, await ctx.restriction()):
                model_egress.require_target(model.provider, model.endpoint)
                with await ctx.call():
                    await ctx.checkpoint()
                    try:
                        pairs = await model_registry.rerank(
                            model, query, docs, timeout=min(model.timeout_seconds, 90.0))
                    except model_registry.ModelError as exc:
                        if not options.allow_degraded or not technical(exc):
                            raise
                        degraded = str(exc)
                    else:
                        if (sorted(i for i, _ in pairs) != list(range(len(pool)))
                                or not all(isfinite(score) for _, score in pairs)):
                            raise NodeError("RERANK_OUTPUT_INVALID")
                        ordered = tuple(pool[i] for i, _ in pairs)
                        scores = {pool[i].key: score for i, score in pairs}
        await recheck(ctx, search)
    before = {c.key: i for i, c in enumerate(pool, 1)}
    raw_order = {key: i for i, key in enumerate(scores, 1)}
    if ctx.comparison:
        ordered = first_per_document(ordered, lambda c: c.key.scope.document_id)
    elif not scores:
        # Without a semantic reranker a hint may reorder the selected evidence
        # but must never displace a body hit across the configured Top N cut.
        ordered = sorted(ordered, key=lambda c: c.rank > options.top_n)
    priority = None
    topics = ()
    if scores and ctx.config.mode == "agents" and not ctx.comparison:
        priority = _research_priority(search, ordered[:options.top_n])
        if priority is not None:
            ordered = sorted(ordered, key=lambda c: c.key != priority)
        if not priority and len(search.queries.queries) == 1:
            topics = _topics(search, ordered, options.top_n)
            if topics:
                leading = {ordered[0].key: 0}
                for key in topics:
                    leading.setdefault(key, len(leading))
                ordered = sorted(ordered, key=lambda c: leading.get(c.key, len(leading)))
    selected = tuple(ordered[:options.top_n])
    result = Ranked(search, selected, scores, bool(scores), priority, topics)
    return Step(resources=ctx.resources, data=result, degraded=degraded, display=dict(
        applied=bool(scores), query_fallback=reason, top_n=options.top_n,
        candidates=[dict(chunk_id=str(c.key.chunk_id), before=before[c.key], after=i,
                         rerank_rank=raw_order.get(c.key), score=scores.get(c.key))
                    for i, c in enumerate(ordered, 1)]))
