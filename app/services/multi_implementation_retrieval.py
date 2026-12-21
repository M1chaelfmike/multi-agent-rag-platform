"""Exact Chunker + Embedding retrieval through S7.6 PublishedDenseQuery."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import struct
from uuid import UUID

import httpx
from sqlalchemy import text

from app.schemas.document_management import (
    MultiRetrievalRequest, MultiRetrievalResponse, RetrievalHit,
)
from app.services.document_management import (
    EmbeddingComputation, _match_embedding, retrieval_chunkers, enabled_embeddings,
)
from app.services.embedding_mock import vector as mock_vector
from app.services.milvus_filter import DenseFilter
from app.services.published_dense_query import PublishedDenseQuery
from app.services.siliconflow_embedding import embed_once


class RetrievalUnavailable(RuntimeError):
    def __init__(self, code: str, message: str, *, status: int = 503):
        self.code = code
        self.status = status
        super().__init__(message)


class QueryEmbeddingTransport:
    async def embed(self, config: EmbeddingComputation, query: str) -> tuple[float, ...]:
        raise NotImplementedError


class MockQueryEmbedding(QueryEmbeddingTransport):
    """Deterministic offline transport. It performs no network access."""

    async def embed(self, config: EmbeddingComputation, query: str) -> tuple[float, ...]:
        raw = mock_vector({
            "kind": "cdp-query/1",
            "model_revision": config.revision,
            "text_sha256": sha256(query.encode("utf-8")).hexdigest(),
        }, config.dimension)
        return struct.unpack(f"<{config.dimension}f", raw)


class SiliconFlowQueryEmbedding(QueryEmbeddingTransport):
    """Formal S7.7 request path. Live execution is opt-in and never implicit."""

    def __init__(
        self,
        api_key: str | None,
        *,
        transport=None,
        allow_live: bool = False,
        timeout: float = 45.0,
    ):
        if transport is not None and not isinstance(transport, httpx.AsyncBaseTransport):
            raise TypeError("a bounded httpx transport is required")
        self.api_key = api_key
        self.transport = transport
        self.allow_live = allow_live
        self.timeout = timeout

    async def embed(self, config: EmbeddingComputation, query: str) -> tuple[float, ...]:
        if config.provider != "siliconflow":
            raise RetrievalUnavailable("EMBEDDING_TRANSPORT_MISMATCH", "selected config is not SiliconFlow")
        if not self.api_key or (not self.transport and not self.allow_live):
            raise RetrievalUnavailable(
                "LIVE_PROVIDER_CALL_NOT_AUTHORIZED",
                "SiliconFlow live query embedding has not been authorized in this environment",
            )
        try:
            batch = await embed_once(
                [query], api_key=self.api_key, dimension=config.dimension,
                transport=self.transport, timeout=self.timeout,
            )
        except Exception as exc:
            raise RetrievalUnavailable(
                "QUERY_EMBEDDING_FAILED", f"selected embedding transport failed: {type(exc).__name__}",
            ) from None
        if batch.dimension != config.dimension or len(batch.vectors) != 1:
            raise RetrievalUnavailable("QUERY_EMBEDDING_MISMATCH", "provider vector identity mismatch")
        return tuple(batch.vectors[0])


class ConfiguredQueryEmbedding(QueryEmbeddingTransport):
    """Dispatch only to the selected provider; never fall back to another model."""

    def __init__(
        self,
        *,
        siliconflow_api_key: str | None = None,
        siliconflow_transport: httpx.AsyncBaseTransport | None = None,
        allow_siliconflow_live: bool = False,
        siliconflow_timeout: float = 45.0,
    ):
        self.mock = MockQueryEmbedding()
        self.siliconflow = SiliconFlowQueryEmbedding(
            siliconflow_api_key,
            transport=siliconflow_transport,
            allow_live=allow_siliconflow_live or siliconflow_transport is not None,
            timeout=siliconflow_timeout,
        )

    async def embed(self, config: EmbeddingComputation, query: str) -> tuple[float, ...]:
        if config.provider == "cdp.local.mock":
            return await self.mock.embed(config, query)
        if config.provider == "siliconflow":
            return await self.siliconflow.embed(config, query)
        raise RetrievalUnavailable(
            "EMBEDDING_TRANSPORT_UNAVAILABLE",
            "no formal query transport exists for the selected embedding provider",
        )


@dataclass(frozen=True)
class SelectedResource:
    confidential: bool
    scope_id: UUID
    index_version_id: UUID
    canonical_document_id: UUID
    logical_document_id: UUID
    build_id: UUID
    embedding_id: UUID
    vector_space: dict
    generation: int


class MultiImplementationRetrieval:
    def __init__(self, published: PublishedDenseQuery, transport: QueryEmbeddingTransport, *,
                 embeddings: list[EmbeddingComputation] | None = None,
                 mock_config: EmbeddingComputation | None = None):
        self.published = published
        self.db = published.db
        self.transport = transport
        self.embeddings = embeddings
        self.mock_config = mock_config

    async def _configs(self) -> list[EmbeddingComputation]:
        if self.embeddings is not None:
            return self.embeddings
        result = await enabled_embeddings(self.db)
        if self.mock_config is not None and all(
                item.identity != self.mock_config.identity for item in result):
            result.append(self.mock_config)
        return result

    async def _selected(self, request: MultiRetrievalRequest,
                        config: EmbeddingComputation) -> list[SelectedResource]:
        rows = (await self.db.execute(text("""
            SELECT sc.scope_id,iv.index_version_id,iv.generation,iv.vector_space,
                   r.doc_id,r.build_id,r.embedding_id,r.model_identity,
                   r.dimension,r.metric,
                   ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
                   v.document_id AS logical_document_id, v.confidential OR k.confidential AS confidential
              FROM v5_index_publication_scopes sc
              JOIN v5_index_current_versions c ON c.scope_id=sc.scope_id
              JOIN v5_dense_index_versions iv ON iv.index_version_id=c.index_version_id
                   AND iv.state='current'
              JOIN v5_index_version_resources r ON r.index_version_id=iv.index_version_id
              JOIN v5_artifacts ba ON ba.artifact_id=r.build_id AND ba.doc_id=r.doc_id
              JOIN v5_documents v ON v.processing_doc_id=r.doc_id AND v.state='active'
                   AND v.current_source_version_id IS NOT NULL
              JOIN v5_knowledge_bases k ON k.kb_id=sc.kb_id
              JOIN v5_document_kb_links l ON l.document_id=v.document_id
                   AND l.kb_id=:kb AND l.state='active' AND l.retrieval_enabled
             WHERE sc.kb_id=:kb
             ORDER BY v.document_id,iv.generation DESC
        """), {"kb": request.kb_id})).mappings().all()
        from app.services.document_lineage import effective_builds_batch
        heads = await effective_builds_batch(
            self.db, document_ids=[row["logical_document_id"] for row in rows],
            strategy_id=request.chunker_id,
        )
        selected = []
        seen = set()
        for row in rows:
            if (row["strategy_id"] != request.chunker_id
                    or not any(b.build_id == row["build_id"]
                               for b in heads.get(row["logical_document_id"], []))):
                continue
            if not _match_embedding(
                config, row["model_identity"] or {}, row["vector_space"] or {},
                row["dimension"], row["metric"],
            ):
                continue
            key = row["doc_id"]
            if key in seen:
                continue
            seen.add(key)
            selected.append(SelectedResource(
                scope_id=row["scope_id"],
                index_version_id=row["index_version_id"],
                canonical_document_id=row["doc_id"], confidential=row["confidential"],
                logical_document_id=row["logical_document_id"],
                build_id=row["build_id"],
                embedding_id=row["embedding_id"],
                vector_space=row["vector_space"],
                generation=row["generation"],
            ))
        return selected

    async def search(self, request: MultiRetrievalRequest) -> MultiRetrievalResponse:
        strategies = {item.strategy_id for item in retrieval_chunkers()}
        if request.chunker_id not in strategies:
            raise RetrievalUnavailable("CHUNKER_NOT_ENABLED", "selected Chunker is not enabled")
        config = next(
            (item for item in await self._configs()
             if item.identity == request.embedding_identity),
            None,
        )
        if config is None:
            raise RetrievalUnavailable("EMBEDDING_NOT_ENABLED", "selected Embedding is not enabled")

        selected = await self._selected(request, config)
        if not selected:
            raise RetrievalUnavailable(
                "NO_AVAILABLE_DOCUMENTS",
                "the selected KB has no formally published document for this Chunker and Embedding",
            )
        # The selected bindings are read under the request transaction. End that
        # read before PublishedDenseQuery opens its own short transactions for
        # each current-pointer proof.
        await self.db.rollback()
        from app.services.model_egress import check_query, content_scope
        from app.services.model_calls import call_context
        with content_scope(*(r.confidential for r in selected)), call_context(
            purpose="query_embedding", manager=self.db.bind, resource_id=request.kb_id,
            model_id=(config.extra_options or {}).get("registry_model_id"),
        ):
            check_query(config)
            vector = await self.transport.embed(config, request.query)
        hits = []
        used_versions = set()
        for resource in selected:
            result = await self.published.search(
                resource.scope_id,
                DenseFilter(
                    kb_id=request.kb_id,
                    build_id=resource.build_id,
                    embedding_id=resource.embedding_id,
                ),
                vector,
                top_k=request.top_k,
            )
            used_versions.add(result.index_version_id)
            for hit in result.hits:
                hits.append((resource, hit))
        if not hits:
            # Authorization can remove every selected document even when the KB
            # itself is visible. This is an explicit unavailable result.
            raise RetrievalUnavailable(
                "NO_AUTHORIZED_AVAILABLE_DOCUMENTS",
                "no document accessible to this user is available for the selected implementation",
            )
        from app.services.retrieval_execution import dense_key
        hits.sort(key=lambda pair: dense_key(
            config.metric, pair[1].distance, pair[0].logical_document_id, pair[1].pk))
        hits = hits[:request.top_k]
        chunk_ids = [hit.metadata["chunk_id"] for _, hit in hits]
        chunk_rows = {}
        if chunk_ids:
            for row in (await self.db.execute(text("""
                SELECT chunk_id,text,seq,build_id,sha FROM v5_chunks
                 WHERE chunk_id IN :ids
            """).bindparams(__import__("sqlalchemy").bindparam("ids", expanding=True)),
                    {"ids": chunk_ids})).mappings():
                chunk_rows[row["chunk_id"]] = row
        items = []
        for resource, hit in hits:
            chunk_id = UUID(hit.metadata["chunk_id"])
            chunk = chunk_rows.get(chunk_id)
            if (chunk is None or chunk["build_id"] != resource.build_id
                    or str(chunk["seq"]) != str(hit.metadata["seq"])
                    or bytes(chunk["sha"]).hex() != hit.metadata["chunk_sha"]):
                continue
            items.append(RetrievalHit(
                document_id=resource.logical_document_id,
                canonical_document_id=resource.canonical_document_id,
                chunk_id=chunk_id, seq=chunk["seq"], text=chunk["text"],
                score=hit.distance,
                index_version_id=resource.index_version_id,
                build_id=resource.build_id, embedding_id=resource.embedding_id,
            ))
        all_docs = set((await self.db.execute(text("""
            SELECT document_id FROM v5_document_kb_links
             WHERE kb_id=:kb AND state='active' AND retrieval_enabled
        """), {"kb": request.kb_id})).scalars().all())
        available = {item.logical_document_id for item in selected}
        return MultiRetrievalResponse(
            kb_id=request.kb_id, chunker_id=request.chunker_id,
            embedding_identity=request.embedding_identity,
            index_versions=sorted(used_versions, key=str),
            available_documents=len(available),
            skipped_documents=sorted(all_docs - available, key=str),
            items=items,
            message=(
                f"已跳过 {len(all_docs - available)} 个未完成所选组合的文档"
                if all_docs - available else None
            ),
        )
