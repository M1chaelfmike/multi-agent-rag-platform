"""Single-Document Retrieval over verified ChunkBuild and Embedding resources."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import text

from app.services.retrieval_execution import AuthorizedDocument, ConsolePlan, ConsoleResource, RetrievalExecution
from app.services.document_access import DocumentAccessService
from app.services.document_lineage import (
    VerifiedBuild,
    verified_build_by_id,
    effective_builds,
)
from app.services.document_management import retrieval_chunkers
from app.services.embedding_freshness import document_embedding_freshness
from app.services.embedding_profile import (
    EmbeddingProfile,
    load_embedding_profile_catalog,
)
from app.services.embedding_resources import (
    EmbeddingArtifact,
    ValidIndexResource,
    embedding_label,
    embeddings_for_build,
    valid_index_resource_for_embedding,
)
from app.services.multi_implementation_retrieval import (
    QueryEmbeddingTransport,
    RetrievalUnavailable,
)
from app.services.processing_events import document_business_code
from app.services.retrieval_runtime import (
    resolve_reranker_info,
)


@dataclass(frozen=True)
class _ResolvedSelection:
    confidential: bool
    document_id: UUID
    processing_doc_id: UUID
    document_name: str
    source_version_id: UUID
    build: VerifiedBuild
    artifact: EmbeddingArtifact
    resource: ValidIndexResource
    metric: str
    database: str


def _check_params(query: str, top_k: int, top_n: int) -> str:
    cleaned = (query or "").strip()
    if not cleaned:
        raise RetrievalUnavailable(
            "QUERY_REQUIRED", "检索 Query 不能为空", status=422,
        )
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise RetrievalUnavailable(
            "TOP_K_INVALID", "TopK 必须在 1 到 100 之间", status=422,
        )
    if type(top_n) is not int or not 1 <= top_n <= 100:
        raise RetrievalUnavailable(
            "TOP_N_INVALID", "TopN 必须在 1 到 100 之间", status=422,
        )
    if top_n > top_k:
        raise RetrievalUnavailable(
            "TOP_N_EXCEEDS_TOP_K", "TopN 不能大于 TopK", status=422,
        )
    return cleaned


class DocumentRetrievalService:
    """ACL-checked single-document retrieval and option cascade."""

    def __init__(
        self,
        api,
        *,
        adapter=None,
        transport: QueryEmbeddingTransport | None = None,
        reranker_transport=None,
    ):
        self.api = api
        self.db = api.db
        self.adapter = adapter
        self.transport = transport
        self.reranker_transport = reranker_transport

    async def options(
        self, document_id: UUID, *, kb_id: UUID | None,
    ) -> dict[str, Any]:
        async with self.api.transaction(share_identity=True):
            doc, _context = await DocumentAccessService(self.api).resolve_document_context(
                document_id, kb_id, action="search",
            )
            source_version_id = doc["current_source_version_id"]
            strategy_names = {
                item.strategy_id: item.display_name
                for item in retrieval_chunkers()
            }
            builds = []
            if source_version_id is not None:
                builds = await effective_builds(
                    self.db,
                    document_id=document_id,
                    processing_doc_id=doc["processing_doc_id"],
                    source_version_id=source_version_id,
                    strategy_names=strategy_names,
                )
            catalog = await load_embedding_profile_catalog(self.db)
            freshness = await document_embedding_freshness(
                self.db,
                document_id=document_id,
                catalog=catalog,
                strategy_names=strategy_names,
            )
            public_builds = []
            version_cache: dict[UUID, Any] = {}
            for build in builds:
                artifacts = await embeddings_for_build(
                    self.db,
                    processing_doc_id=doc["processing_doc_id"],
                    build_id=build.build_id,
                )
                searchable_count = 0
                for artifact in artifacts:
                    resource = await valid_index_resource_for_embedding(
                        self.db,
                        processing_doc_id=doc["processing_doc_id"],
                        build_id=build.build_id,
                        embedding_id=artifact.embedding_id,
                        profile=artifact.profile,
                        kb_id=kb_id,
                        version_cache=version_cache,
                    )
                    if resource is not None:
                        searchable_count += 1
                if searchable_count == 0:
                    continue
                entry = build.public()
                entry["embedding_count"] = searchable_count
                public_builds.append(entry)
            return {
                "document_id": document_id,
                "document_name": doc["name"],
                "current_source_version_id": source_version_id,
                "builds": public_builds,
                "default_profile": (
                    catalog.default_profile.public(is_default=True)
                    if catalog.default_profile is not None else None
                ),
                "default_profile_error": catalog.default_error,
                "freshness": freshness.public(catalog=catalog),
                "reranker": await self._reranker_public(),
            }

    async def _reranker_public(self) -> dict[str, Any] | None:
        info = await resolve_reranker_info(self.db)
        if info is None:
            return None
        return {
            "display_name": info.display_name,
            "model": info.model,
            "available": info.available,
            "reason": info.reason,
        }

    async def embeddings(
        self,
        document_id: UUID,
        build_id: UUID,
        *,
        kb_id: UUID | None,
    ) -> dict[str, Any]:
        async with self.api.transaction(share_identity=True):
            doc, _context = await DocumentAccessService(self.api).resolve_document_context(
                document_id, kb_id, action="search",
            )
            source_version_id = doc["current_source_version_id"]
            if source_version_id is None:
                return {"build_id": build_id, "items": [], "unavailable_count": 0}
            names = {
                item.strategy_id: item.display_name
                for item in retrieval_chunkers()
            }
            build = await verified_build_by_id(
                self.db,
                document_id=document_id,
                processing_doc_id=doc["processing_doc_id"],
                source_version_id=source_version_id,
                build_id=build_id,
                strategy_names=names,
            )
            if build is None or not build.is_effective:
                raise RetrievalUnavailable(
                    "CHUNK_BUILD_NOT_AVAILABLE",
                    "所选 ChunkBuild 不属于当前 Document 的有效版本",
                    status=404,
                )
            catalog = await load_embedding_profile_catalog(self.db)
            artifacts = await embeddings_for_build(
                self.db,
                processing_doc_id=doc["processing_doc_id"],
                build_id=build_id,
            )
            cache: dict[UUID, Any] = {}
            items = []
            unavailable = 0
            for artifact in artifacts:
                resource = await valid_index_resource_for_embedding(
                    self.db,
                    processing_doc_id=doc["processing_doc_id"],
                    build_id=build_id,
                    embedding_id=artifact.embedding_id,
                    profile=artifact.profile,
                    kb_id=kb_id,
                    version_cache=cache,
                )
                if resource is None:
                    unavailable += 1
                    continue
                items.append(self._embedding_option(
                    artifact, resource, catalog.default_profile,
                ))
            items.sort(key=lambda item: (
                not item["is_default_profile"],
                item["provider_display_name"],
                item["model"],
                item["dimension"],
                item["created_at"],
                item["embedding_id"],
            ))
            return {
                "build_id": build_id,
                "build": build.public(),
                "items": items,
                "unavailable_count": unavailable,
            }

    @staticmethod
    def _embedding_option(
        artifact: EmbeddingArtifact,
        resource: ValidIndexResource,
        default_profile: EmbeddingProfile | None,
    ) -> dict[str, Any]:
        profile = artifact.profile
        return {
            "embedding_id": artifact.embedding_id,
            "build_id": artifact.build_id,
            "profile_key": profile.key,
            "label": embedding_label(profile),
            "provider": profile.provider,
            "provider_display_name": profile.provider_display_name,
            "model": profile.model,
            "revision": profile.revision,
            "revision_status": profile.revision_status,
            "dimension": profile.dimension,
            "metric": profile.metric,
            "created_at": artifact.verified_at,
            "embedding_state": "verified",
            "resource_state": resource.index_state,
            "index_state": resource.index_state,
            "index_version_id": resource.index_version_id,
            "index_label": resource.index_label,
            "index_dimension": resource.scope.dimension,
            "searchable": True,
            "is_default_profile": (
                default_profile is not None
                and default_profile.key == profile.key
            ),
        }

    async def _resolve_selection(
        self,
        document_id: UUID,
        build_id: UUID,
        embedding_id: UUID,
        kb_id: UUID | None,
    ) -> _ResolvedSelection:
        async with self.api.transaction(share_identity=True):
            doc, _context = await DocumentAccessService(self.api).resolve_document_context(
                document_id, kb_id, action="search",
            )
            source_version_id = doc["current_source_version_id"]
            if source_version_id is None:
                raise RetrievalUnavailable(
                    "SOURCE_VERSION_MISSING", "当前 Document 没有可用源版本", status=409,
                )
            names = {
                item.strategy_id: item.display_name
                for item in retrieval_chunkers()
            }
            build = await verified_build_by_id(
                self.db,
                document_id=document_id,
                processing_doc_id=doc["processing_doc_id"],
                source_version_id=source_version_id,
                build_id=build_id,
                strategy_names=names,
            )
            if build is None or not build.is_effective:
                raise RetrievalUnavailable(
                    "CHUNK_BUILD_NOT_AVAILABLE",
                    "所选 ChunkBuild 不属于当前 Document 的有效版本",
                    status=404,
                )
            artifact = next(
                (
                    item for item in await embeddings_for_build(
                        self.db,
                        processing_doc_id=doc["processing_doc_id"],
                        build_id=build_id,
                    )
                    if item.embedding_id == embedding_id
                ),
                None,
            )
            if artifact is None:
                raise RetrievalUnavailable(
                    "EMBEDDING_NOT_AVAILABLE",
                    "所选 Embedding 不属于该 ChunkBuild",
                    status=404,
                )
            resource = await valid_index_resource_for_embedding(
                self.db,
                processing_doc_id=doc["processing_doc_id"],
                build_id=build_id,
                embedding_id=embedding_id,
                profile=artifact.profile,
                kb_id=kb_id,
            )
            if resource is None:
                raise RetrievalUnavailable(
                    "MILVUS_RESOURCE_UNAVAILABLE",
                    "所选 Embedding 没有可检索的有效 Milvus/IndexVersion 资源",
                    status=409,
                )
            confidential = doc["confidential"]
            if kb_id is not None:
                kb_private = await self.db.scalar(text(
                    "SELECT confidential FROM v5_knowledge_bases WHERE kb_id=:kb"
                ), {"kb": kb_id})
                confidential = confidential or kb_private is not False
            return _ResolvedSelection(
                confidential=confidential,
                document_id=document_id,
                processing_doc_id=doc["processing_doc_id"],
                document_name=doc["name"],
                source_version_id=source_version_id,
                build=build,
                artifact=artifact,
                resource=resource,
                metric=artifact.profile.metric,
                database=resource.scope.database,
            )

    async def search(
        self,
        document_id: UUID,
        *,
        kb_id: UUID | None,
        build_id: UUID,
        embedding_id: UUID,
        query: str,
        top_k: int,
        top_n: int,
        rerank: bool | None = None,
        **options,
    ) -> dict[str, Any]:
        cleaned = _check_params(query, top_k, top_n)
        selection = await self._resolve_selection(
            document_id, build_id, embedding_id, kb_id,
        )
        profile = selection.artifact.profile
        document = AuthorizedDocument(document_id, selection.processing_doc_id,
                                      selection.document_name, selection.confidential,
                                      selection.source_version_id, ())
        resource = selection.resource
        resolved = ConsoleResource(document, selection.build, selection.artifact,
                                   resource.index_version_id, resource.generation,
                                   resource.index_state, resource.stored_object_id,
                                   (kb_id,) if kb_id else (), (), resource.scope)
        plan = ConsolePlan(selection.confidential, profile, resolved.binding_kb_ids,
                           {}, (document,), (resolved,), {})

        async def recheck():
            latest = await self._resolve_selection(document_id, build_id, embedding_id, kb_id)
            if (selection.source_version_id != latest.source_version_id
                    or resource.index_version_id != latest.resource.index_version_id
                    or resource.stored_object_id != latest.resource.stored_object_id):
                raise RetrievalUnavailable("RETRIEVAL_SCOPE_CHANGED", "资源已变化，请重新查询", status=409)

        result = await RetrievalExecution(self, plan, recheck, single=True).search(
            cleaned, top_k, top_n, rerank, **options)
        return {
            "document_id": selection.document_id,
            "document_code": document_business_code(selection.document_id),
            "document_name": selection.document_name,
            "build_id": selection.build.build_id,
            "embedding_profile": profile.public(),
            **result,
        }
