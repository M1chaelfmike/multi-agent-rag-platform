"""ACL-scoped multi-KB Retrieval Console with document and chunk deduplication."""
from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import bindparam, select, text

from app.models.knowledge import KnowledgeBase
from app.repositories import index_versions as index_repo
from app.services.document_access import DocumentAccessService
from app.services.document_lineage import (
    effective_builds_batch,
)
from app.services.document_management import retrieval_chunkers
from app.services import retrieval_text
from app.services.document_retrieval import (
    _check_params,
)
from app.services.embedding_profile import (
    EmbeddingProfile,
    load_embedding_profile_catalog,
)
from app.services.embedding_resources import (
    embedding_rows_by_builds,
)
from app.services.index_version_contract import IndexVersionError
from app.services.multi_implementation_retrieval import (
    QueryEmbeddingTransport,
    RetrievalUnavailable,
)
from app.services.retrieval_runtime import (
    resolve_reranker_info,
)


from app.services.retrieval_execution import (
    AuthorizedDocument, ConsolePlan, ConsoleResource, RetrievalExecution, require_unchanged,
)


class RetrievalConsoleService:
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

    async def options(self) -> dict[str, Any]:
        async with self.api.transaction():
            kb_rows = (await self.db.execute(
                select(
                    KnowledgeBase.kb_id,
                    KnowledgeBase.name,
                    KnowledgeBase.visibility,
                    KnowledgeBase.confidential,
                ).where(
                    self.api.policy.library_search(),
                    ~KnowledgeBase.settings.has_key("internal_kind"),
                ).order_by(KnowledgeBase.name, KnowledgeBase.kb_id)
            )).mappings().all()
            catalog = await load_embedding_profile_catalog(self.db)
            reranker = await resolve_reranker_info(self.db)
            return {
                "knowledge_bases": [
                    {
                        "id": row["kb_id"],
                        "name": row["name"],
                        "visibility": row["visibility"],
                        "confidential": bool(row["confidential"]),
                        "scope": "Confidential" if row["confidential"] else "Ordinary",
                    }
                    for row in kb_rows
                ],
                "embedding_profiles": [
                    item.public(
                        is_default=(
                            catalog.default_profile is not None
                            and catalog.default_profile.key == item.key
                        )
                    )
                    for item in catalog.profiles
                ],
                "default_profile_key": (
                    catalog.default_profile.key
                    if catalog.default_profile is not None else None
                ),
                "default_profile_error": catalog.default_error,
                "chunkers": [
                    {
                        "strategy_id": item.strategy_id,
                        "display_name": item.display_name,
                        "strategy_revision": item.strategy_revision,
                    }
                    for item in retrieval_chunkers()
                ],
                "reranker": (
                    {
                        "display_name": reranker.display_name,
                        "model": reranker.model,
                        "available": reranker.available,
                        "reason": reranker.reason,
                    }
                    if reranker is not None else None
                ),
            }

    async def _authorized_kbs(
        self, selected_kb_ids: list[UUID],
    ) -> dict[UUID, dict[str, Any]]:
        rows = (await self.db.execute(
            select(
                KnowledgeBase.kb_id,
                KnowledgeBase.name,
                KnowledgeBase.visibility,
                KnowledgeBase.confidential,
            ).where(
                KnowledgeBase.kb_id.in_(selected_kb_ids),
                self.api.policy.library_search(),
                ~KnowledgeBase.settings.has_key("internal_kind"),
            )
        )).mappings().all()
        found = {row["kb_id"]: dict(row) for row in rows}
        if len(found) != len(selected_kb_ids):
            # Do not disclose which requested KB was unauthorized.
            raise RetrievalUnavailable(
                "KB_ACCESS_DENIED",
                "所选知识库范围包含无权访问的资源",
                status=404,
            )
        return found

    async def _authorized_documents(
        self,
        selected_kb_ids: list[UUID],
        kb_names: dict[UUID, str],
    ) -> list[AuthorizedDocument]:
        can_confidential = await DocumentAccessService(
            self.api,
        ).can_manage_document_confidentiality()
        rows = (await self.db.execute(text("""
            SELECT DISTINCT v.document_id,v.processing_doc_id,v.name,
                            v.confidential,v.current_source_version_id
              FROM v5_documents v
              JOIN v5_document_kb_links l
                ON l.document_id=v.document_id
             WHERE v.state='active'
               AND l.state='active' AND l.retrieval_enabled
               AND l.kb_id IN :kbs
               AND (v.confidential=false OR :can_confidential)
               AND (:sa OR NOT EXISTS (
                   SELECT FROM resource_grants g WHERE g.grantee_id=:actor AND g.doc_id=v.processing_doc_id
                    AND g.action IN ('view','search') AND g.effect='deny' AND g.revoked_at IS NULL
                    AND (g.expiry IS NULL OR g.expiry>clock_timestamp())))
             ORDER BY v.name,v.document_id
        """).bindparams(bindparam("kbs", expanding=True)), {
            "kbs": selected_kb_ids,
            "can_confidential": bool(can_confidential),
            "actor": self.api.policy.actor, "sa": await DocumentAccessService(self.api).is_super_admin(),
        })).mappings().all()
        doc_ids = [row["document_id"] for row in rows]
        source_ids: dict[UUID, set[UUID]] = {}
        sources: dict[UUID, list[str]] = {}
        if doc_ids:
            link_rows = (await self.db.execute(text("""
                SELECT DISTINCT l.document_id,l.kb_id
                  FROM v5_document_kb_links l
                 WHERE l.document_id IN :docs
                   AND l.kb_id IN :kbs
                   AND l.state='active' AND l.retrieval_enabled
                 ORDER BY l.document_id,l.kb_id
            """).bindparams(
                bindparam("docs", expanding=True),
                bindparam("kbs", expanding=True),
            ), {
                "docs": doc_ids,
                "kbs": selected_kb_ids,
            })).mappings().all()
            for link in link_rows:
                source_ids.setdefault(link["document_id"], set()).add(link["kb_id"])
                name = kb_names.get(link["kb_id"])
                if name and name not in sources.setdefault(link["document_id"], []):
                    sources[link["document_id"]].append(name)
        return [
            AuthorizedDocument(
                document_id=row["document_id"],
                processing_doc_id=row["processing_doc_id"],
                name=row["name"],
                confidential=bool(row["confidential"]),
                source_version_id=row["current_source_version_id"],
                source_kbs=tuple(sorted(sources.get(row["document_id"], []))),
                kb_ids=frozenset(source_ids.get(row["document_id"], ())),
            )
            for row in rows
        ]

    async def _current_resources(
        self,
        *,
        profile: EmbeddingProfile,
        selected_kb_ids: list[UUID],
        kb_names: dict[UUID, str],
        strict: bool = False,
    ) -> dict[tuple[UUID, UUID, UUID], list[dict[str, Any]]]:
        rows = (await self.db.execute(text("""
            SELECT sc.kb_id,cp.index_version_id,iv.generation,r.doc_id,
                   r.build_id,r.embedding_id,r.stored_object_id
              FROM v5_index_current_versions cp
              JOIN v5_dense_index_versions iv
                ON iv.index_version_id=cp.index_version_id
               AND iv.scope_id=cp.scope_id AND iv.state='current'
              JOIN v5_index_publication_scopes sc ON sc.scope_id=cp.scope_id
              JOIN v5_index_version_resources r
                ON r.index_version_id=iv.index_version_id
             WHERE sc.kb_id IN :kbs
               AND sc.vector_space_id=:profile_key
               AND iv.state='current'
             ORDER BY iv.generation DESC,r.stored_object_id
        """).bindparams(bindparam("kbs", expanding=True)), {
            "kbs": selected_kb_ids,
            "profile_key": profile.key,
        })).mappings().all()
        validated: dict[UUID, list[Any]] = {}
        grouped: dict[tuple[UUID, UUID, UUID], list[dict[str, Any]]] = {}
        for row in rows:
            version_id = row["index_version_id"]
            if version_id not in validated:
                version = await index_repo.get_version(self.db, version_id)
                if version is None or version.state != "current":
                    if strict:
                        raise IndexVersionError("Current version changed during inventory")
                    validated[version_id] = []
                else:
                    try:
                        validated[version_id] = list(
                            await index_repo.resolve_query_resources(
                                self.db, version,
                            )
                        )
                    except IndexVersionError:
                        if strict:
                            raise
                        validated[version_id] = []
            resource = next(
                (
                    item for item in validated[version_id]
                    if item.stored_object_id == row["stored_object_id"]
                ),
                None,
            )
            if resource is None:
                continue
            scope = resource.scope
            if (
                scope.doc_id != row["doc_id"]
                or scope.build_id != row["build_id"]
                or scope.embedding_id != row["embedding_id"]
                or scope.space_fp != profile.key
            ):
                continue
            kb_id = resource.binding_kb_id or scope.kb_id
            kb_name = kb_names.get(kb_id)
            if kb_name is None:
                continue
            key = (row["doc_id"], row["build_id"], row["embedding_id"])
            grouped.setdefault(key, []).append({
                "index_version_id": version_id,
                "generation": int(row["generation"]),
                "stored_object_id": row["stored_object_id"],
                "scope": scope,
                "binding_kb_id": kb_id,
                "kb_name": kb_name,
                "index_state": "current",
            })
        return grouped

    async def searchable_pairs(self, kb_ids: list[UUID], *, profile_key=None) -> set[tuple[UUID, UUID]]:
        """Count each KB binding before search deduplicates cross-library documents."""
        from app.services.lexical_index import published_projections

        catalog = await load_embedding_profile_catalog(self.db)
        if not catalog.profiles:
            raise RetrievalUnavailable("PROFILE_UNAVAILABLE", "当前没有可用的检索配置")
        candidates = []
        for profile in catalog.profiles:
            if profile_key and profile.key != profile_key:
                continue
            plan = await self._plan(selected_kb_ids=kb_ids, profile=profile, chunker_id=None,
                                    strategy_names={}, inventory=True)
            candidates.extend(plan.resources)
        scope = {r.build.build_id: r.document.processing_doc_id for r in candidates}
        published = {p.build_id for p in await published_projections(self.db, scope, require_content=True)
                     if scope.get(p.build_id) == p.doc_id}
        return {(kb, r.document.document_id) for r in candidates for kb in r.binding_kb_ids
                if r.build.build_id in published and r.index_state == "current" and r.build.is_effective
                and r.build.source_version_id == r.document.source_version_id}

    async def _plan(
        self,
        *,
        selected_kb_ids: list[UUID],
        profile: EmbeddingProfile,
        chunker_id: str | None,
        strategy_names: dict[str, str],
        inventory: bool = False,
    ) -> ConsolePlan:
        kb_rows = await self._authorized_kbs(selected_kb_ids)
        kb_names = {kb_id: row["name"] for kb_id, row in kb_rows.items()}
        documents = await self._authorized_documents(selected_kb_ids, kb_names)
        builds_by_doc = await effective_builds_batch(
            self.db,
            document_ids=[item.document_id for item in documents],
            strategy_names=strategy_names,
            strategy_id=chunker_id,
        )
        all_builds = [
            build
            for builds in builds_by_doc.values()
            for build in builds
        ]
        embeddings_by_build = await embedding_rows_by_builds(
            self.db, build_ids=[item.build_id for item in all_builds],
        )
        current = await self._current_resources(
            profile=profile,
            selected_kb_ids=selected_kb_ids,
            kb_names=kb_names, strict=inventory,
        )
        resources: list[ConsoleResource] = []
        with_embedding = 0
        missing_embedding = 0
        milvus_not_ready = 0
        no_build = 0
        for document in documents:
            builds = builds_by_doc.get(document.document_id, [])
            if not builds:
                no_build += 1
                missing_embedding += 1
                continue
            matched_doc = False
            selected_for_doc: list[ConsoleResource] = []
            for build in builds:
                artifacts = [
                    item for item in embeddings_by_build.get(build.build_id, [])
                    if retrieval_text.current(item.snapshot, strategy_revision=build.strategy_revision)
                    and item.profile.key == profile.key
                    and item.profile.vector_space.compatible_with(profile.vector_space)
                ]
                if not artifacts:
                    continue
                matched_doc = True
                for artifact in artifacts:
                    grouped = current.get(
                        (document.processing_doc_id, build.build_id, artifact.embedding_id),
                        [],
                    )
                    grouped = [row for row in grouped if row["binding_kb_id"] in document.kb_ids]
                    if not grouped:
                        continue
                    by_object: dict[UUID, list[dict[str, Any]]] = {}
                    for item in grouped:
                        by_object.setdefault(item["stored_object_id"], []).append(item)
                    options = []
                    for object_id, items in by_object.items():
                        first = items[0]
                        names = tuple(sorted({
                            value["kb_name"] for value in items
                        }))
                        options.append((len({i["binding_kb_id"] for i in items}), int(first["generation"]), object_id, first, names))
                    options.sort(key=lambda item: (-item[0], -item[1], str(item[2])))
                    for _, generation, object_id, first, names in (options if inventory else options[:1]):
                        selected_for_doc.append(ConsoleResource(
                            document=document,
                            build=build,
                            artifact=artifact,
                            index_version_id=first["index_version_id"],
                            generation=generation,
                            index_state="current",
                            stored_object_id=object_id,
                            binding_kb_ids=tuple(dict.fromkeys(
                                item["binding_kb_id"] for item in grouped
                                if item["stored_object_id"] == object_id
                            )),
                            source_kbs=names,
                            scope=first["scope"],
                        ))
                    if not inventory:
                        break
            if not matched_doc:
                missing_embedding += 1
                continue
            with_embedding += 1
            if not selected_for_doc:
                milvus_not_ready += 1
                continue
            # Search always receives chunker_id, so one effective build remains
            # per Document. This guard keeps coverage deterministic otherwise.
            selected_for_doc.sort(
                key=lambda item: (
                    item.build.strategy_id,
                    item.build.build_id,
                )
            )
            resources.extend(selected_for_doc if inventory else selected_for_doc[:1])

        coverage = {
            "selected_kb_count": len(selected_kb_ids),
            "authorized_document_count": len(documents),
            "with_embedding_document_count": with_embedding,
            "missing_embedding_document_count": missing_embedding,
            "milvus_not_ready_document_count": milvus_not_ready,
            "searchable_document_count": len(resources),
            "no_chunk_build_document_count": no_build,
        }
        return ConsolePlan(
            confidential=any(row["confidential"] for row in kb_rows.values())
                         or any(item.document.confidential for item in resources),
            profile=profile,
            selected_kb_ids=tuple(selected_kb_ids),
            kb_names=kb_names,
            documents=tuple(documents),
            resources=tuple(resources),
            coverage=coverage,
        )

    @staticmethod
    def _validate_selection(body: dict[str, Any]) -> tuple[list[UUID], str, str | None]:
        raw_ids = body.get("kb_ids") or []
        kb_ids = list(dict.fromkeys(raw_ids))
        if not kb_ids or any(not isinstance(item, UUID) for item in kb_ids):
            raise RetrievalUnavailable(
                "KB_SCOPE_REQUIRED", "至少选择一个有权访问的知识库", status=422,
            )
        profile_key = str(body.get("profile_key") or "").strip()
        if not profile_key:
            raise RetrievalUnavailable(
                "EMBEDDING_PROFILE_REQUIRED", "必须选择 Embedding Profile", status=422,
            )
        chunker_id = body.get("chunker_id")
        if chunker_id is not None:
            chunker_id = str(chunker_id).strip() or None
        return kb_ids, profile_key, chunker_id

    async def coverage(self, body: dict[str, Any]) -> dict[str, Any]:
        kb_ids, profile_key, chunker_id = self._validate_selection(body)
        async with self.api.transaction():
            catalog = await load_embedding_profile_catalog(self.db)
            profile = catalog.find(profile_key)
            if profile is None:
                raise RetrievalUnavailable(
                    "EMBEDDING_PROFILE_UNAVAILABLE",
                    "所选 Embedding Profile 不存在或当前不可用",
                    status=404,
                )
            strategies = retrieval_chunkers()
            strategy_names = {item.strategy_id: item.display_name for item in strategies}
            if chunker_id is not None and chunker_id not in strategy_names:
                raise RetrievalUnavailable(
                    "CHUNKER_NOT_ENABLED", "所选 Chunking Strategy 未启用", status=422,
                )
            plan = await self._plan(
                selected_kb_ids=kb_ids,
                profile=profile,
                chunker_id=chunker_id,
                strategy_names=strategy_names,
            )
            return {
                "profile": profile.public(is_default=(
                    catalog.default_profile is not None
                    and catalog.default_profile.key == profile.key
                )),
                "chunker_id": chunker_id,
                "coverage": plan.coverage,
            }

    async def compatibility_search(self, request, profile):
        from app.services import retrieval_configuration as policy
        async with self.api.transaction():
            _, settings = await policy.load(self.db)
        policy.resolve(settings, {"mode": "dense"})
        plans = []
        result = await self.search(dict(kb_ids=[request.kb_id], profile_key=profile.key,
                                        chunker_id=request.chunker_id, top_k=request.top_k,
                                        top_n=request.top_k, query=request.query, rerank=False),
                                   resolved=plans)
        plan = plans[0]
        if not plan.resources:
            raise RetrievalUnavailable("NO_AVAILABLE_DOCUMENTS", "无已发布的授权文档")
        if not result["items"]:
            raise RetrievalUnavailable("NO_AUTHORIZED_AVAILABLE_DOCUMENTS", "无可访问的结果")
        ids = {d.document_id: d.processing_doc_id for d in plan.documents}
        skipped = set(ids) - {r.document.document_id for r in plan.resources}
        return dict(kb_id=request.kb_id, chunker_id=request.chunker_id,
                    embedding_identity=request.embedding_identity,
                    index_versions=sorted({r.index_version_id for r in plan.resources}, key=str),
                    available_documents=len({i["document_id"] for i in result["items"]}),
                    skipped_documents=sorted(skipped, key=str), message=result["message"],
                    items=[dict(i, canonical_document_id=ids[i["document_id"]]) for i in result["items"]])

    async def search(self, body: dict[str, Any], *, resolved=None) -> dict[str, Any]:
        kb_ids, profile_key, chunker_id = self._validate_selection(body)
        if chunker_id is None:
            raise RetrievalUnavailable(
                "CHUNKER_STRATEGY_REQUIRED",
                "全局检索必须选择一个 Chunking Strategy，以解析每个文档唯一有效的 ChunkBuild",
                status=422,
            )
        query = str(body.get("query") or "")
        top_k = body.get("top_k", 10)
        top_n = body.get("top_n", 10)
        cleaned = _check_params(query, top_k, top_n)
        rerank = body.get("rerank")
        options = {key: body[key] for key in (
            "mode", "allowed_modes", "dense_top_k", "lexical_top_k", "fusion_top_k", "rrf_k", "min_rerank_score",
            "diversify_documents",
        ) if key in body}
        async with self.api.transaction():
            catalog = await load_embedding_profile_catalog(self.db)
            profile = catalog.find(profile_key)
            if profile is None:
                raise RetrievalUnavailable(
                    "EMBEDDING_PROFILE_UNAVAILABLE",
                    "所选 Embedding Profile 不存在或当前不可用",
                    status=404,
                )
            strategies = retrieval_chunkers()
            strategy_names = {item.strategy_id: item.display_name for item in strategies}
            if chunker_id not in strategy_names:
                raise RetrievalUnavailable(
                    "CHUNKER_NOT_ENABLED", "所选 Chunking Strategy 未启用", status=422,
                )
            plan = await self._plan(
                selected_kb_ids=kb_ids,
                profile=profile,
                chunker_id=chunker_id,
                strategy_names=strategy_names,
            )
            profile_is_default = (
                catalog.default_profile is not None
                and catalog.default_profile.key == profile.key
            )
        if resolved is not None:
            resolved.append(plan)
        if not plan.resources:
            return {
                "profile": profile.public(is_default=profile_is_default),
                "chunker_id": chunker_id,
                "coverage": plan.coverage,
                "top_k": top_k,
                "top_n": top_n,
                "unique_candidate_count": 0,
                "actual_mode": options.get("mode", "dense"),
                "insufficient_evidence": True,
                "items": [],
                "reranked": False,
                "reranker_status": "not_needed",
                "reranker_model": None,
                "reranker_error": None,
                "message": "授权范围内没有具有所选 Embedding Profile 且 Milvus 资源就绪的文档。",
            }

        async def recheck():
            async with self.api.transaction():
                now = await self._plan(selected_kb_ids=kb_ids, profile=profile,
                                       chunker_id=chunker_id, strategy_names=strategy_names)
                require_unchanged(plan.resources, now.resources)

        result = await RetrievalExecution(self, plan, recheck).search(cleaned, top_k, top_n, rerank, **options)
        return {
            "profile": profile.public(is_default=profile_is_default),
            "chunker_id": chunker_id,
            "coverage": plan.coverage,
            **result,
            "message": (
                f"已将 {plan.coverage['missing_embedding_document_count']} 个缺少对应 Embedding "
                "的文档排除在本次检索之外。"
                if plan.coverage["missing_embedding_document_count"] else None
            ),
        }
