"""Shared execution over resources resolved by a current human or delegated session."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Any
from uuid import UUID

from anyio import to_thread
from sqlalchemy import bindparam, text

from app.schemas.dynamic_configuration import ConfigurationError
from app.services import retrieval_text
from app.services.document_lineage import VerifiedBuild
from app.services.embedding_profile import EmbeddingProfile
from app.services.embedding_resources import EmbeddingArtifact, embedding_label
from app.services.milvus_filter import DenseFilter, DenseScope, build_filter_plan
from app.services.model_calls import call_context
from app.services.model_egress import check_query, content_scope, current_restriction
from app.services.multi_implementation_retrieval import QueryEmbeddingTransport, RetrievalUnavailable
from app.services.processing_events import document_business_code
from app.services.retrieval_runtime import execute_rerank, resolve_reranker_info


async def _query_vector(
    transport: QueryEmbeddingTransport,
    profile: EmbeddingProfile,
    query: str,
) -> tuple[float, ...]:
    try:
        vector = await transport.embed(profile.computation(), query)
    except (RetrievalUnavailable, ConfigurationError):
        raise
    except Exception as exc:
        raise RetrievalUnavailable(
            "QUERY_EMBEDDING_FAILED",
            f"Query Embedding 生成失败：{type(exc).__name__}",
            status=502,
        ) from None
    if tuple is not type(vector) and list is not type(vector):
        raise RetrievalUnavailable(
            "QUERY_EMBEDDING_MISMATCH", "Query Embedding 返回格式无效", status=502,
        )
    if len(vector) != profile.dimension:
        raise RetrievalUnavailable(
            "QUERY_EMBEDDING_DIMENSION_MISMATCH",
            f"Query 向量维度 {len(vector)} 与 Profile 维度 {profile.dimension} 不一致",
            status=502,
        )
    values = []
    for item in vector:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise RetrievalUnavailable(
                "QUERY_EMBEDDING_INVALID", "Query 向量包含非数值", status=502,
            )
        amount = float(item)
        if not isfinite(amount):
            raise RetrievalUnavailable(
                "QUERY_EMBEDDING_INVALID", "Query 向量包含非有限值", status=502,
            )
        values.append(amount)
    return tuple(values)


@dataclass(frozen=True)
class AuthorizedDocument:
    document_id: UUID
    processing_doc_id: UUID
    name: str
    confidential: bool
    source_version_id: UUID | None
    source_kbs: tuple[str, ...]
    kb_ids: frozenset[UUID] = frozenset()


@dataclass(frozen=True)
class ConsoleResource:
    document: AuthorizedDocument
    build: VerifiedBuild
    artifact: EmbeddingArtifact
    index_version_id: UUID
    generation: int
    index_state: str
    stored_object_id: UUID
    binding_kb_ids: tuple[UUID, ...]
    source_kbs: tuple[str, ...]
    scope: DenseScope

    @property
    def metric(self) -> str:
        return self.artifact.profile.metric

    @property
    def index_label(self) -> str:
        return f"Index V{self.generation}"


@dataclass(frozen=True)
class ConsolePlan:
    confidential: bool
    profile: EmbeddingProfile
    selected_kb_ids: tuple[UUID, ...]
    kb_names: dict[UUID, str]
    documents: tuple[AuthorizedDocument, ...]
    resources: tuple[ConsoleResource, ...]
    coverage: dict[str, Any]


@dataclass
class Candidate:
    document: AuthorizedDocument
    build: VerifiedBuild
    artifact: EmbeddingArtifact
    resource: ConsoleResource
    chunk_id: UUID
    seq: int
    text: str
    retrieval_input: str
    distance: float | None
    source_kbs: set[str]
    metadata: dict
    dense_rank: int | None = None
    rerank_score: float | None = None
    lexical_rank: int | None = None
    lexical_score: float | None = None
    lexical_projection_id: UUID | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None

    @property
    def lineage_key(self) -> tuple[UUID, UUID, UUID]:
        return (
            self.document.processing_doc_id,
            self.build.build_id,
            self.chunk_id,
        )



def resource_identity(resource):
    return (resource.document.document_id, resource.document.source_version_id,
            resource.build.build_id, resource.artifact.embedding_id, resource.index_version_id,
            resource.stored_object_id, frozenset(resource.binding_kb_ids))


def require_unchanged(before, after):
    if {resource_identity(r) for r in before} != {resource_identity(r) for r in after}:
        raise RetrievalUnavailable("RETRIEVAL_SCOPE_CHANGED", "授权范围或资源版本已变化，请重新查询", status=409)


def dense_key(metric, distance, document, *tie):
    if not isfinite(distance):
        raise RetrievalUnavailable("MILVUS_SCORE_INVALID", "向量检索返回无效分数", status=502)
    return (distance if metric == "l2" else -distance, str(document), *tie)


def fuse(dense, lexical, k):
    """RRF uses one-based ranks. Same text in distinct lineages remains independent."""
    merged = {row.lineage_key: row for row in dense}
    for row in lexical:
        candidate = merged.setdefault(row.lineage_key, row)
        candidate.lexical_rank = row.lexical_rank
        candidate.lexical_score = row.lexical_score
        candidate.lexical_projection_id = row.lexical_projection_id
        candidate.source_kbs.update(row.source_kbs)
    for row in merged.values():
        row.rrf_score = sum(1 / (k + rank) for rank in (row.dense_rank, row.lexical_rank)
                            if rank is not None)
    ordered = sorted(merged.values(), key=lambda row: (
        -row.rrf_score, row.dense_rank or 10**9, row.lexical_rank or 10**9, row.lineage_key))
    for rank, row in enumerate(ordered, 1):
        row.rrf_rank = rank
    return ordered


def diversify(rows):
    """Stable rank discount for repeated documents, without a per-document quota."""
    counts = Counter()
    priorities = []
    for rank, row in enumerate(rows, 1):
        document_id = row.document.document_id
        counts[document_id] += 1
        priorities.append((rank * counts[document_id], rank, row))
    return [row for _, _, row in sorted(priorities)]


class RetrievalExecution:
    def __init__(self, service, plan, recheck, *, single=False):
        self.api, self.db = service.api, service.db
        self.adapter, self.transport = service.adapter, service.transport
        self.reranker_transport = service.reranker_transport
        self.plan, self.recheck, self.single = plan, recheck, single
        self.duplicates = 0
        self.counts = Counter()
        self.lexical_counts = Counter()
        self.timings = {}

    async def _search_round(
        self,
        resources: list[ConsoleResource],
        vector: tuple[float, ...],
        limit: int,
    ) -> tuple[list[Candidate], set[UUID]]:
        """Search each physical document scope and validate chunks before dedup."""
        raw: list[tuple[ConsoleResource, dict[str, Any]]] = []
        exhausted: set[UUID] = set()
        for resource in resources:
            if limit >= resource.scope.chunk_count:
                effective_limit = resource.scope.chunk_count
            else:
                effective_limit = limit
            plan = build_filter_plan(
                resource.scope,
                DenseFilter(
                    doc_id=resource.document.processing_doc_id,
                    build_id=resource.build.build_id,
                    embedding_id=resource.artifact.embedding_id,
                ),
            )
            hits = await to_thread.run_sync(
                self.adapter.filtered_search, plan, vector, effective_limit,
            )
            self.counts[str(resource.build.build_id)] += len(hits)
            for hit in hits:
                raw.append((resource, hit))
            if len(hits) < effective_limit or effective_limit >= resource.scope.chunk_count:
                exhausted.add(resource.document.document_id)

        if not raw:
            return [], exhausted
        chunk_ids: list[UUID] = []
        for _resource, hit in raw:
            try:
                chunk_ids.append(UUID(str(hit["metadata"]["chunk_id"])))
            except (ValueError, TypeError):
                continue
        unique_ids = list(dict.fromkeys(chunk_ids))
        chunks: dict[UUID, dict[str, Any]] = {}
        if unique_ids:
            async with self.api.transaction():
                rows = (await self.db.execute(text("""
                    SELECT chunk_id,build_id,seq,sha,text,metadata
                      FROM v5_chunks
                     WHERE chunk_id IN :ids
                """).bindparams(bindparam("ids", expanding=True)), {
                    "ids": unique_ids,
                })).mappings().all()
            chunks = {row["chunk_id"]: dict(row) for row in rows}

        by_key: dict[tuple[UUID, UUID, UUID], Candidate] = {}
        for resource, hit in raw:
            metadata = hit["metadata"]
            try:
                chunk_id = UUID(str(metadata["chunk_id"]))
            except (ValueError, TypeError):
                continue
            chunk = chunks.get(chunk_id)
            if chunk is None:
                continue
            if (
                str(chunk["build_id"]) != str(resource.build.build_id)
                or int(chunk["seq"]) != int(metadata["seq"])
                or bytes(chunk["sha"]).hex() != metadata["chunk_sha"]
            ):
                continue
            if not retrieval_text.knowledge_candidate(chunk["metadata"]):
                self.navigation_filtered = True
                continue
            key = (
                resource.document.processing_doc_id,
                resource.build.build_id,
                chunk_id,
            )
            distance = float(hit["distance"])
            existing = by_key.get(key)
            if existing is None:
                by_key[key] = Candidate(
                    document=resource.document,
                    build=resource.build,
                    artifact=resource.artifact,
                    resource=resource,
                    chunk_id=chunk_id,
                    seq=int(chunk["seq"]),
                    text=str(chunk["text"]), metadata=chunk["metadata"],
                    retrieval_input=retrieval_text.rerank(chunk, resource.artifact),
                    distance=distance,
                    source_kbs=set(resource.source_kbs),
                )
                continue
            self.duplicates += 1
            existing.source_kbs.update(resource.source_kbs)
            better = (
                distance < existing.distance
                if resource.metric == "l2"
                else distance > existing.distance
            )
            if better:
                existing.distance = distance
                existing.resource = resource
                existing.artifact = resource.artifact
                existing.retrieval_input = retrieval_text.rerank(chunk, resource.artifact)
        return list(by_key.values()), exhausted


    async def query_vector(self, profile, cleaned):
        return await _query_vector(self.transport, profile, cleaned)

    def candidate_pool(self, ordered, limit):
        return ordered[:limit]

    comparison = False

    async def dense(self, cleaned, top_k, attribution):
        plan, profile = self.plan, self.plan.profile
        started = perf_counter()
        with content_scope(plan.confidential), call_context(**attribution, purpose="query_embedding",
                                                         model_id=profile.registry_model_id):
            check_query(profile)
            if self.adapter is None:
                raise RetrievalUnavailable("MILVUS_UNAVAILABLE", "Milvus 暂不可用", status=503)
            if self.transport is None:
                raise RetrievalUnavailable("EMBEDDING_TRANSPORT_UNAVAILABLE", "向量服务不可用", status=503)
            vector = await self.query_vector(profile, cleaned)
        self.timings["embedding"] = (perf_counter()-started)*1000
        started = perf_counter()
        resources = list(plan.resources)
        if any(
            item.scope.database != self.adapter.database
            for item in resources
        ):
            raise RetrievalUnavailable(
                "MILVUS_DATABASE_MISMATCH",
                "IndexVersion 所需的 Milvus 数据库与当前连接不一致",
                status=503,
            )
        accumulated: dict[tuple[UUID, UUID, UUID], Candidate] = {}
        active_resources = list(resources)
        limit = top_k * 2 if self.single else max(top_k * 2, 8)
        self.navigation_filtered = False
        while active_resources:
            try:
                round_items, exhausted = await self._search_round(
                    active_resources, vector, limit,
                )
            except RetrievalUnavailable:
                raise
            except Exception as exc:
                raise RetrievalUnavailable(
                    "MILVUS_SEARCH_FAILED",
                    f"Milvus 检索失败：{type(exc).__name__}",
                    status=502,
                ) from None
            for item in round_items:
                existing = accumulated.get(item.lineage_key)
                if existing is None:
                    accumulated[item.lineage_key] = item
                    continue
                self.duplicates += 1
                existing.source_kbs.update(item.source_kbs)
                better = (
                    item.distance < existing.distance
                    if profile.metric == "l2"
                    else item.distance > existing.distance
                )
                if better:
                    existing.distance = item.distance
                    existing.resource = item.resource
                    existing.artifact = item.artifact
                    existing.retrieval_input = item.retrieval_input
            active_resources = [
                item for item in active_resources
                if item.document.document_id not in exhausted
            ]
            if (self.single and not self.navigation_filtered) or len(accumulated) >= top_k or limit >= 1024:
                break
            limit = min(1024, limit * 2)


        ordered = sorted(accumulated.values(), key=lambda row: dense_key(
            profile.metric, row.distance, row.document.document_id,
            0 if self.single else row.seq, str(row.chunk_id)))
        for rank, row in enumerate(ordered, 1):
            row.dense_rank = rank
        self.timings["dense"] = (perf_counter()-started)*1000
        return ordered

    async def lexical(self, cleaned, limit):
        from app.services import lexical_index
        from sqlalchemy.exc import OperationalError

        resources = {r.build.build_id: r for r in self.plan.resources}
        scope = {key: r.document.processing_doc_id for key, r in resources.items()}
        started = perf_counter()
        try:
            async with self.api.transaction():
                rows = await lexical_index.search(self.db, scope, cleaned, limit, comparison=self.comparison)
        except lexical_index.LexicalUnavailable as exc:
            raise RetrievalUnavailable(str(exc), "词项投影未就绪或校验失败", status=409) from None
        except (TimeoutError, OperationalError):
            raise RetrievalUnavailable("LEXICAL_UNAVAILABLE", "词项检索暂不可用", status=503) from None
        finally:
            self.timings["lexical"] = (perf_counter()-started)*1000
        result = []
        for rank, row in enumerate(rows, 1):
            r = resources[row["build_id"]]
            result.append(Candidate(
                r.document, r.build, r.artifact, r, row["chunk_id"], row["seq"], row["text"],
                retrieval_text.resolve(row, None)[0], None, set(r.source_kbs), row["metadata"],
                lexical_rank=row.get("original_rank") or rank, lexical_score=float(row["bm25"]),
                lexical_projection_id=row["projection_id"],
            ))
        self.lexical_counts = Counter(str(c.build.build_id) for c in result)
        return result

    async def check_delivery(self, candidates):
        await self.recheck()
        ids = {item.lexical_projection_id for item in candidates if getattr(item, "lexical_projection_id", None)}
        if ids:
            async with self.api.transaction():
                count = await self.db.scalar(text("""
                    SELECT count(*) FROM v5_lexical_projections
                    WHERE published AND projection_id=ANY(CAST(:ids AS uuid[]))
                """), dict(ids=list(ids)))
            if count != len(ids):
                raise RetrievalUnavailable("LEXICAL_NOT_PUBLISHED", "词项发布状态已变化", status=409)

    async def search(self, cleaned, top_k, top_n, rerank, *, mode="dense", dense_top_k=None,
                     lexical_top_k=None, fusion_top_k=None, rrf_k=60, min_rerank_score=None,
                     allowed_modes=("dense", "lexical", "hybrid"), diversify_documents=False):
        started = perf_counter()
        plan = self.plan
        kb_ids = plan.selected_kb_ids
        attribution = dict(actor_id=self.api.policy.actor, manager=self.db.bind,
                           resource_id=plan.resources[0].document.document_id if self.single
                           else kb_ids[0] if len(kb_ids) == 1 else None)
        if mode not in {"dense", "lexical", "hybrid"}:
            raise RetrievalUnavailable("RETRIEVAL_MODE_INVALID", "检索模式无效", status=422)
        if mode not in allowed_modes:
            raise RetrievalUnavailable("RETRIEVAL_MODE_DISABLED", "检索模式未开放", status=403)
        actual = mode
        reasons = []
        dense, lexical = [], []
        if mode != "lexical":
            try:
                dense = await self.dense(cleaned, dense_top_k or top_k, attribution)
            except RetrievalUnavailable as exc:
                if mode != "hybrid" or "lexical" not in allowed_modes or exc.status in (401, 403) or exc.code not in {
                    "MILVUS_UNAVAILABLE", "MILVUS_SEARCH_FAILED", "QUERY_EMBEDDING_FAILED",
                    "EMBEDDING_TRANSPORT_UNAVAILABLE", "QUERY_EMBEDDING_UNAVAILABLE",
                }:
                    raise
                reasons.append(exc.code)
                actual = "lexical"
        if mode != "dense":
            try:
                lexical = await self.lexical(cleaned, lexical_top_k or top_k)
            except RetrievalUnavailable as exc:
                if (actual != "hybrid" or "dense" not in allowed_modes
                        or exc.code not in {"LEXICAL_NOT_PUBLISHED", "LEXICAL_UNAVAILABLE"}):
                    raise
                reasons.append(exc.code)
                actual = "dense"
        before_fusion = perf_counter()
        if actual == "hybrid":
            pool = self.candidate_pool(dense, dense_top_k or top_k)
            ordered = fuse(pool, lexical, rrf_k)
            self.duplicates += len(pool) + len(lexical) - len(ordered)
            self.timings["fusion"] = (perf_counter()-before_fusion)*1000
        else:
            ordered = dense if actual == "dense" else lexical
        diversified = bool(diversify_documents and not self.single and actual == "hybrid")
        candidates = self.candidate_pool(diversify(ordered) if diversified else ordered, top_k)
        after_limit = len(candidates)
        before_rerank = perf_counter()
        reranker_info = None
        if rerank is not False and candidates:
            await self.check_delivery(candidates)
            async with self.api.transaction():
                private_now = await current_restriction(
                    self.api.db, {item.document.document_id for item in candidates}, kb_ids)
                reranker_info = await resolve_reranker_info(self.api.db)
        rerank_meta = {
            "reranked": False,
            "reranker_status": "not_requested" if rerank is False else "not_needed",
            "reranker_model": None,
            "reranker_error": None,
        }
        if rerank is not False and candidates:
            pool = candidates[:min(len(candidates), 50)]
            with content_scope(plan.confidential, private_now), call_context(**attribution):
                order, rerank_meta = await execute_rerank(
                    reranker_info,
                    query=cleaned,
                    documents=[item.retrieval_input for item in pool],
                    transport=self.reranker_transport,
                )
            if rerank_meta.get("reranked"):
                reordered = []
                for index, score in order:
                    item = pool[index]
                    item.rerank_score = score
                    reordered.append(item)
                candidates = reordered + candidates[len(pool):]
        self.timings["rerank"] = (perf_counter()-before_rerank)*1000
        if rerank_meta.get("reranker_error"):
            reasons.append(rerank_meta["reranker_error"])
        if min_rerank_score is not None and rerank is not False:
            candidates = [c for c in candidates if c.rerank_score is not None and
                          c.rerank_score >= min_rerank_score]
        if diversified and rerank_meta["reranked"]:
            # Only reorder the scored prefix. Never promote an unscored tail over it.
            scored = sum(c.rerank_score is not None for c in candidates)
            candidates[:scored] = diversify(candidates[:scored])
        chosen = candidates[:top_n]
        await self.check_delivery(chosen)
        items = []
        for item in chosen:
            current_doc = item.document
            sources = sorted(item.source_kbs)
            items.append({
                "rank": len(items) + 1,
                "dense_rank": item.dense_rank,
                "source_kb_ids": list(item.resource.binding_kb_ids),
                "source_version_id": current_doc.source_version_id,
                "markdown_id": item.build.markdown_id,
                "pages": item.metadata.get("pages", []),
                "heading_path": item.metadata.get("heading_path", []),
                "score": (item.rrf_score if actual == "hybrid" else
                          item.lexical_score if actual == "lexical" else item.distance),
                "lexical_rank": item.lexical_rank,
                "lexical_score": item.lexical_score,
                "lexical_projection_id": item.lexical_projection_id,
                "rrf_rank": item.rrf_rank,
                "rrf_score": item.rrf_score,
                "vector_score": item.distance,
                "rerank_score": item.rerank_score,
                "document_id": current_doc.document_id,
                "document_code": document_business_code(current_doc.document_id),
                "document_name": current_doc.name,
                "chunk_id": item.chunk_id,
                "seq": item.seq,
                "text": item.text,
                "build_id": item.build.build_id,
                "build_label": item.build.label,
                "build_strategy_id": item.build.strategy_id,
                "build_strategy_revision": item.build.strategy_revision,
                "embedding_id": item.artifact.embedding_id,
                "embedding_label": embedding_label(item.artifact.profile),
                "embedding_profile_key": item.artifact.profile.key,
                "embedding_provider": item.artifact.profile.provider_display_name,
                "embedding_model": item.artifact.profile.model,
                "embedding_dimension": item.artifact.profile.dimension,
                "index_version_id": item.resource.index_version_id,
                "index_label": item.resource.index_label,
                "index_state": item.resource.index_state,
                "source_kbs": sources,
            })

        # Only the reauthenticated administrator receives pre-cut positions. No
        # text, raw query or scores are persisted. Bound the response for large scopes.
        trace = {}
        if getattr(getattr(self.api, "actor", None), "role", None) == "SUPER_ADMIN" and not self.single:
            trace = dict(dense_pool=[(str(c.build.build_id), c.seq) for c in dense[:2400]],
                         dense_pool_truncated=len(dense) > 2400)
        self.timings["total"] = (perf_counter()-started)*1000
        return dict(items=items, top_k=top_k, top_n=top_n, **rerank_meta,
                    diversified=diversified, actual_mode=actual, degraded_reason=", ".join(reasons) or None,
                    insufficient_evidence=not chosen,
                    unique_candidate_count=len(ordered) if self.single else after_limit,
                    diagnostics=dict(resource_hits=dict(self.counts), before_limit=len(ordered),
                                     lexical_hits=dict(self.lexical_counts), dense_before_limit=len(dense),
                                     after_limit=after_limit, duplicates=self.duplicates,
                                     after_filter=len(candidates), returned=len(chosen),
                                     documents=dict(Counter(str(c.document.document_id) for c in ordered)),
                                     timings_ms=self.timings, **trace))
