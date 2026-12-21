"""S7.8 document lifecycle projections built from S7.3-S7.7 persisted identities."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import select, text

from app.models.document_management import DocumentKBLink
from app.models.knowledge import KBDocument, KnowledgeBase
from app.services.chunking.configuration import REGISTRY, accept as accept_chunking, candidates, load as load_chunking
from app.services.document_storage import DocumentBlobStore, StagedSource
from app.schemas.document_management import (
    ChunkPage, ChunkView, DocumentCardView, DocumentDetailView, DocumentPage,
    EmbeddingConfig, EnabledConfigurationView, KBLinkView, MarkdownVersionView,
    MatrixCellView, ProcessingHistoryEvent, ProcessingMatrixView, SourceVersionView,
    StrategyConfig, UploadView,
)


_DOCUMENT_ACTIONS = (
    "view", "process", "modify", "delete", "control", "select",
    "preview", "history", "download", "search", "reuse",
)


class DocumentNotFound(LookupError):
    pass


class DocumentConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class EmbeddingComputation:
    identity: str
    provider: str
    model: str
    revision: str
    dimension: int
    metric: str
    binding_revision: int
    target_space: str
    shard_size: int = 128
    extra_options: dict[str, Any] | None = None


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _jsonb(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _current_rules(row, expected):
    from app.services.retrieval_text import BUDGET, parameters
    return (row["strategy_id"] == "cdp_native"
            and row["implementation_rev"] == expected["implementation_rev"]
            and row["strategy_revision"] == expected["strategy_revision"]
            and row["build_options"] == expected["params"]
            and row["projection"] == dict(version=BUDGET, parameters=parameters(BUDGET)))


def _match_embedding(config: EmbeddingComputation, identity: dict, vector_space: dict,
                     dimension: int, metric: str) -> bool:
    return (
        identity.get("registry_id") == config.identity
        and identity.get("provider") == config.provider
        and identity.get("model") == config.model
        and identity.get("revision") == config.revision
        and vector_space.get("metric") == metric
        and dimension == config.dimension
    )


def _embedding_view(config: EmbeddingComputation) -> EmbeddingConfig:
    return EmbeddingConfig(
        identity=config.identity,
        display_name=f"{config.provider} · {config.model}",
        provider=config.provider,
        model=config.model,
        revision=config.revision,
        dimension=config.dimension,
        metric=config.metric,
        binding_revision=config.binding_revision,
        target_space=config.target_space,
    )


def _strategy_configs(infos) -> list[StrategyConfig]:
    return [
        StrategyConfig(
            strategy_id=item.strategy_id,
            display_name=item.display_name,
            strategy_revision=item.strategy_rev,
        )
        for item in infos
    ]


def historical_chunkers() -> list[StrategyConfig]:
    """Resource labels do not require permission to build or an installed tokenizer."""
    return _strategy_configs(REGISTRY.list_strategies())


def retrieval_chunkers() -> list[StrategyConfig]:
    return _strategy_configs([REGISTRY.business_info()])


async def enabled_chunkers(db) -> list[StrategyConfig]:
    _, settings = await load_chunking(db)
    return _strategy_configs(candidates(settings))


async def eligible_execution_rows(rows, *, db):
    """Managed execution requires evidence for the current deployed adapter and endpoint."""
    from app.db.bootstrap_runtime import bootstrap_store
    from app.services.model_directory import require_eligible
    from app.services.model_registry import ModelError
    from app.services.provider_configuration import provider_operation

    if not bootstrap_store().managed or not rows:
        return rows
    result = []
    async with provider_operation(db=db) as settings:
        for row in rows:
            try:
                require_eligible(settings, row)
            except ModelError:
                continue
            result.append(row)
    return result


async def enabled_embeddings(db) -> list[EmbeddingComputation]:
    rows = (await db.execute(text("""
        SELECT r.*
          FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
         WHERE r.capability='embedding' AND r.enabled AND r.visible AND i.enabled AND i.visible
         ORDER BY r.provider_id,r.api_model_name,r.id
    """))).mappings().all()
    result = []
    for row in await eligible_execution_rows(rows, db=db):
        metadata = row["model_metadata"] if isinstance(row["model_metadata"], dict) else {}
        provider_id = row["provider_id"]
        is_provider_contract = (
            provider_id in {"siliconflow", "cloud"}
            and row["api_model_name"] == "Qwen/Qwen3-Embedding-8B"
        )
        is_siliconflow_bge = (
            provider_id == "siliconflow"
            and row["api_model_name"] == "BAAI/bge-m3"
        )
        identity = metadata.get("embedding_identity")
        migration_revision = str(
            metadata.get("embedding_revision")
            or metadata.get("model_revision")
            or ("provider_managed_unpinned" if is_provider_contract else "configured-v1")
        )
        options_preview = metadata.get("embedding_options")
        options_preview = dict(options_preview) if isinstance(options_preview, dict) else {}
        is_mock_contract = (
            provider_id == "local"
            and row["api_model_name"] == "counter"
            and identity == "mock:sha256:1"
            and migration_revision == "cdp-mock-sha256/1"
            and options_preview.get("target_space") == "mock-only/1"
        )
        if not identity:
            identity = (
                "siliconflow/provider-managed"
                if is_provider_contract or is_siliconflow_bge
                else str(row["id"])
            )
        revision = migration_revision
        native_dimension = metadata.get("dimension") or metadata.get("embedding_dimension")
        if type(native_dimension) is not int or not 1 <= native_dimension <= 65536:
            continue
        options = metadata.get("embedding_options")
        options = dict(options) if isinstance(options, dict) else {}
        dimension = native_dimension
        requested_dim = metadata.get("output_dimension") or options.get("dimensions")
        if requested_dim is not None:
            if type(requested_dim) is not int or not 1 <= requested_dim <= native_dimension:
                continue
            if is_provider_contract:
                from app.services import embedding_real_contract as provider_contract
                if requested_dim not in provider_contract.SUPPORTED_DIMENSIONS:
                    continue
            dimension = requested_dim
        options["native_dimension"] = native_dimension
        metric = metadata.get("embedding_metric") or options.get("metric", "cosine")
        if metric not in ("cosine", "l2", "ip"):
            continue
        result.append(EmbeddingComputation(
            identity=identity,
            provider=(
                "siliconflow" if is_provider_contract
                else "cdp.local.mock" if is_mock_contract
                else provider_id
            ),
            model=row["api_model_name"],
            revision=revision,
            dimension=dimension,
            metric=metric,
            binding_revision=int(options.get("binding_rev", 0)),
            target_space=str(options.get(
                "target_space",
                "siliconflow-provider-managed/1"
                if provider_id == "siliconflow" or is_provider_contract
                else f"{row['provider_id']}-embedding/1",
            )),
            shard_size=int(options.get("shard_size", 128)),
            extra_options={**options, "registry_model_id": str(row["id"])},
        ))
    return result


async def resolve_run_embeddings(db) -> list[EmbeddingComputation]:
    """Resolve the active embedding model(s) for a new Run from Default Model / Registry.

    Prefers system_default_models.kb_embedding_model_id when explicitly configured and
    enabled. Only an inherited slot can use the legacy list of executable models.
    Never guesses dimensions or falls back to a global default dimension.
    """
    all_enabled = await enabled_embeddings(db)
    if not all_enabled:
        return []
    default_id = await db.scalar(text("""
        SELECT kb_embedding_model_id FROM system_default_models WHERE singleton
    """))
    if default_id is not None:
        matched = [
            item for item in all_enabled
            if (item.extra_options or {}).get("registry_model_id") == str(default_id)
        ]
        return matched
    if await db.scalar(text("SELECT kb_explicit FROM system_default_models WHERE singleton")):
        return []
    return all_enabled


def mock_embedding(dimension: int = 8, metric: str = "cosine") -> EmbeddingComputation:
    """Explicit test/offline config. It is never returned merely because it exists here."""
    return EmbeddingComputation(
        identity="mock:sha256:1",
        provider="cdp.local.mock",
        model="counter",
        revision="cdp-mock-sha256/1",
        dimension=dimension,
        metric=metric,
        binding_revision=1,
        target_space="mock-only/1",
    )


class DocumentService:
    def __init__(self, api, blobs: DocumentBlobStore, *,
                 embeddings: list[EmbeddingComputation] | None = None):
        self.api = api
        self.db = api.db
        self.blobs = blobs
        self._configured_embeddings = embeddings

    async def _embedding_configs(self) -> list[EmbeddingComputation]:
        return (
            self._configured_embeddings
            if self._configured_embeddings is not None
            else await enabled_embeddings(self.db)
        )

    async def configurations(self, *, historical: bool = False) -> EnabledConfigurationView:
        from app.schemas.document_management import VlmModelConfig

        async with self.api.transaction(share_identity=True):
            vlm_rows = (await self.db.execute(text("""
                SELECT r.*
                  FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
                 WHERE r.capability='vlm_caption' AND r.enabled AND r.visible AND i.enabled AND i.visible
                 ORDER BY (r.id = (SELECT vlm_caption_model_id FROM system_default_models WHERE singleton)) DESC,
                          r.is_default DESC, r.display_name ASC
            """))).mappings().all()
            return EnabledConfigurationView(
                chunkers=historical_chunkers() if historical else await enabled_chunkers(self.db),
                embeddings=[_embedding_view(item) for item in await self._embedding_configs()],
                vlm_models=[VlmModelConfig(**{k: r[k] for k in (
                    "id", "display_name", "api_model_name", "provider_id", "enabled"
                )}) for r in await eligible_execution_rows(vlm_rows, db=self.db)],
            )

    async def _anchor(self, content_id: UUID, filename: str) -> UUID:
        owner = self.api.owner
        await self.db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {
            "key": f"document-anchor:{owner}",
        })
        anchor = (await self.db.execute(text("""
            SELECT kb_id FROM v5_knowledge_bases
             WHERE owner_id=:owner AND slug='_cdp_document_processing'
               AND state='active'
        """), {"owner": owner})).scalar_one_or_none()
        if anchor is None:
            anchor = uuid4()
            await self.db.execute(text("""
                INSERT INTO v5_knowledge_bases(
                    kb_id,owner_id,slug,name,description,visibility,confidential,
                    state,settings,config_rev,binding_rev,policy_epoch,rev
                ) VALUES(
                    :kb,:owner,'_cdp_document_processing','文档处理空间',NULL,'private',
                    true,'active',CAST(:settings AS jsonb),0,0,0,0
                )
            """), {
                "kb": anchor, "owner": owner,
                "settings": _jsonb({"internal_kind": "document_processing_anchor"}),
            })
        doc_id = uuid4()
        await self.db.execute(text("""
            INSERT INTO kb_documents(
                kb_document_id,kb_id,content_id,creator_id,name,confidential,state,
                overrides,metadata,metadata_rev,policy_epoch,publish_generation,rev
            ) VALUES(
                :doc,:kb,:content,:owner,:name,true,'active',NULL,'{}'::jsonb,0,0,0,0
            )
        """), {
            "doc": doc_id, "kb": anchor, "content": content_id,
            "owner": owner, "name": filename,
        })
        await self._grant_document(doc_id, owner)
        self.api.checks.require(
            KBDocument, doc_id, self.api.policy.document("view", "process")
        )
        return doc_id

    async def _grant_document(self, processing_doc_id: UUID, grantee: UUID) -> None:
        for action in _DOCUMENT_ACTIONS:
            await self.db.execute(text("""
                INSERT INTO resource_grants(
                    grant_id,grantee_id,doc_id,action,effect,rev
                ) VALUES(:grant,:grantee,:doc,:action,'allow',0)
            """), {
                "grant": uuid4(), "grantee": grantee,
                "doc": processing_doc_id, "action": action,
            })

    async def _register_content(self, staged: StagedSource) -> tuple[UUID, tuple[UUID, int] | None]:
        from app.services.document_upload import lock_and_check_unique_sha256

        await lock_and_check_unique_sha256(
            self.db, staged.sha256, conflict_cls=DocumentConflict,
        )
        existing = (await self.db.execute(text("""
            SELECT content_id FROM contents
             WHERE domain=:domain AND sha256=:sha AND state='verified'
             LIMIT 1
        """), {"domain": "cdp-document-originals-v1", "sha": staged.sha256})).scalar_one_or_none()
        if existing is not None:
            self.blobs.discard_staged(staged)
            return existing, None
        object_id, content_id = uuid4(), uuid4()
        generation = await self.db.scalar(text("SELECT nextval('storage_generation')"))
        key = await self.blobs.publish_async(staged, object_id, generation)
        backend = self.blobs.backend
        try:
            await self.db.execute(text("""
                INSERT INTO stored_objects(
                    object_id,generation,backend,object_key,object_version,
                    checksum,size,state,attempt_id,rev
                ) VALUES(:object,:generation,:backend,:key,:version,:sha,:size,'live',NULL,0)
            """), {
                "object": object_id, "generation": generation, "backend": backend,
                "key": key,
                "version": str(generation), "sha": staged.sha256, "size": staged.size_bytes,
            })
            await self.db.execute(text("""
                INSERT INTO contents(
                    content_id,domain,sha256,size,object_id,generation,state,rev
                ) VALUES(:content,:domain,:sha,:size,:object,:generation,'verified',0)
            """), {
                "content": content_id, "domain": "cdp-document-originals-v1",
                "sha": staged.sha256, "size": staged.size_bytes,
                "object": object_id, "generation": generation,
            })
        except Exception:
            try:
                self.blobs.remove(backend, key)
            except Exception:
                pass
            raise
        return content_id, (object_id, generation)

    async def upload(self, filename: str, content: bytes, *,
                     request_key: str | None = None, process: bool = True) -> UploadView:
        if process:
            raise DocumentConflict("downstream processing is locked at UPLOAD")
        staged = await self.blobs.stage(filename, content)
        document_id, source_id, entry_id = uuid4(), uuid4(), uuid4()
        published: tuple[UUID, int] | None = None
        try:
            async with self.api.transaction():
                content_id, published = await self._register_content(staged)
                processing_doc_id = await self._anchor(content_id, staged.name)
                await self.db.execute(text("""
                    INSERT INTO v5_documents(
                        document_id,processing_doc_id,owner_id,name,extension,
                        mime_type,size_bytes,sha256,latest_source_revision,
                        current_source_version_id,state,created_at,updated_at,rev
                    ) VALUES(
                        :document,:processing,:owner,:name,:extension,:mime,:size,
                        :sha,1,NULL,'active',clock_timestamp(),clock_timestamp(),0
                    )
                """), {
                    "document": document_id, "processing": processing_doc_id,
                    "owner": self.api.owner, "name": staged.name,
                    "extension": staged.extension, "mime": staged.mime_type,
                    "size": staged.size_bytes, "sha": staged.sha256,
                })
                await self.db.execute(text("""
                    INSERT INTO v5_document_source_versions(
                        source_version_id,document_id,processing_doc_id,revision,content_id,filename,
                        extension,mime_type,size_bytes,sha256,state,created_by,created_at
                    ) VALUES(
                        :source,:document,:processing,1,:content,:name,:extension,:mime,:size,
                        :sha,'active',:actor,clock_timestamp()
                    )
                """), {
                    "source": source_id, "document": document_id,
                    "processing": processing_doc_id, "content": content_id,
                    "name": staged.name, "extension": staged.extension,
                    "mime": staged.mime_type, "size": staged.size_bytes,
                    "sha": staged.sha256, "actor": self.api.owner,
                })
                await self.db.execute(text("""
                    UPDATE v5_documents SET current_source_version_id=:source
                     WHERE document_id=:document
                """), {"source": source_id, "document": document_id})
                await self._entry(
                    entry_id, document_id, source_id, "upload",
                    request_key or f"upload:{source_id}", {"filename": staged.name},
                    state="queued" if process else "cancelled",
                )
                if process:
                    await self._queue_update(document_id, kind="upload")
                detail = await self._detail(document_id)
                return UploadView(
                    document=detail, source_version_id=source_id,
                    processing_entry_id=entry_id,
                )
        except Exception:
            if published is not None:
                key = f"s78/{published[0].hex}.{published[1]}"
                try:
                    self.blobs.remove(self.blobs.backend, key)
                except Exception:
                    pass
            raise

    async def _entry(self, entry_id: UUID, document_id: UUID, source_id: UUID | None,
                     kind: str, request_key: str, details: dict,
                     *, state: str = "queued") -> None:
        await self.db.execute(text("""
            INSERT INTO v5_document_processing_entries(
                entry_id,document_id,source_version_id,kind,request_key,state,
                details,requested_by,created_at,updated_at
            ) VALUES(
                :entry,:document,:source,:kind,:key,:state,CAST(:details AS jsonb),
                :actor,clock_timestamp(),clock_timestamp()
            )
        """), {
            "entry": entry_id, "document": document_id, "source": source_id,
            "kind": kind, "key": request_key, "details": _jsonb(details),
            "actor": self.api.owner, "state": state,
        })

    async def replace(self, document_id: UUID, filename: str, content: bytes, *,
                      request_key: str | None = None, process: bool = True) -> UploadView:
        if process:
            raise DocumentConflict("downstream processing is locked at UPLOAD")
        staged = await self.blobs.stage(filename, content)
        source_id, entry_id = uuid4(), uuid4()
        published: tuple[UUID, int] | None = None
        try:
            async with self.api.transaction():
                doc = await self._owned_document(document_id, "modify")
                content_id, published = await self._register_content(staged)
                revision = doc["latest_source_revision"] + 1
                await self.db.execute(text("""
                    INSERT INTO v5_document_source_versions(
                        source_version_id,document_id,processing_doc_id,revision,content_id,filename,
                        extension,mime_type,size_bytes,sha256,state,created_by,created_at
                    ) VALUES(
                        :source,:document,:processing,:revision,:content,:name,:extension,:mime,
                        :size,:sha,'active',:actor,clock_timestamp()
                    )
                """), {
                    "source": source_id, "document": document_id, "revision": revision,
                    "processing": doc["processing_doc_id"],
                    "content": content_id, "name": staged.name,
                    "extension": staged.extension, "mime": staged.mime_type,
                    "size": staged.size_bytes, "sha": staged.sha256,
                    "actor": self.api.owner,
                })
                await self.db.execute(text("""
                    UPDATE v5_documents SET current_source_version_id=:source,
                        latest_source_revision=:revision,name=:name,extension=:extension,
                        mime_type=:mime,size_bytes=:size,sha256=:sha,
                        updated_at=clock_timestamp(),rev=rev+1
                     WHERE document_id=:document
                """), {
                    "source": source_id, "revision": revision, "name": staged.name,
                    "extension": staged.extension, "mime": staged.mime_type,
                    "size": staged.size_bytes, "sha": staged.sha256,
                    "document": document_id,
                })
                await self.db.execute(text("""
                    UPDATE kb_documents d SET content_id=:content,name=:name,rev=d.rev+1
                      FROM v5_documents v
                     WHERE v.document_id=:document
                       AND d.kb_document_id=v.processing_doc_id
                """), {
                    "content": content_id, "name": staged.name,
                    "document": document_id,
                })
                await self._entry(
                    entry_id, document_id, source_id, "replace",
                    request_key or f"replace:{source_id}", {"filename": staged.name},
                    state="queued" if process else "cancelled",
                )
                if process:
                    await self._queue_update(document_id, kind="replace")
                return UploadView(
                    document=await self._detail(document_id),
                    source_version_id=source_id,
                    processing_entry_id=entry_id,
                )
        except Exception:
            if published is not None:
                try:
                    self.blobs.remove(
                        self.blobs.backend,
                        f"s78/{published[0].hex}.{published[1]}",
                    )
                except Exception:
                    pass
            else:
                self.blobs.discard_staged(staged)
            raise

    async def _queue_update(self, document_id: UUID, *, kind: str) -> None:
        from app.services.document_bulk_update import DocumentUpdateScanner

        row = (await self.db.execute(text("""
            SELECT * FROM v5_documents
             WHERE document_id=:document AND state='active'
        """), {"document": document_id})).mappings().one()
        await DocumentUpdateScanner(self).queue_in_transaction(row, kind=kind)

    async def list_documents(self, *, limit: int = 100, offset: int = 0,
                             query: str | None = None) -> DocumentPage:
        async with self.api.transaction(share_identity=True):
            clauses = ["v.state='active'"]
            params: dict[str, Any] = {}
            if query:
                clauses.append("v.name ILIKE :query")
                params["query"] = f"%{query}%"
            rows = (await self.db.execute(text("""
                SELECT v.* FROM v5_documents v
                 WHERE """ + " AND ".join(clauses) + """
                 ORDER BY v.updated_at DESC,v.document_id
            """), params)).mappings().all()
            visible = [row for row in rows if await self._can_view(row)]
            selected = visible[offset:offset + limit]
            return DocumentPage(
                total=len(visible),
                items=[
                    DocumentCardView(
                        document_id=row["document_id"], name=row["name"],
                        extension=row["extension"], size_bytes=row["size_bytes"],
                        updated_at=row["updated_at"],
                    )
                    for row in selected
                ],
            )

    async def _has_doc_grant(self, processing_doc_id: UUID, action: str,
                             *, allow_owner: bool = True) -> bool:
        owner = await self.db.scalar(text("""
            SELECT owner_id FROM v5_documents WHERE processing_doc_id=:doc
        """), {"doc": processing_doc_id})
        if allow_owner and owner == self.api.owner:
            return True
        return bool(await self.db.scalar(text("""
            SELECT EXISTS(
                SELECT 1 FROM resource_grants
                 WHERE grantee_id=:actor AND doc_id=:doc
                   AND action IN ('view',:action) AND effect='allow'
                   AND revoked_at IS NULL
                   AND (expiry IS NULL OR expiry>clock_timestamp())
            ) AND NOT EXISTS(
                SELECT 1 FROM resource_grants
                 WHERE grantee_id=:actor AND doc_id=:doc
                   AND action IN ('view',:action) AND effect='deny'
                   AND revoked_at IS NULL
                   AND (expiry IS NULL OR expiry>clock_timestamp())
            )
        """), {"actor": self.api.owner, "doc": processing_doc_id, "action": action}))

    async def _has_doc_deny(self, processing_doc_id: UUID, action: str) -> bool:
        return bool(await self.db.scalar(text("""
            SELECT EXISTS(
                SELECT 1 FROM resource_grants
                 WHERE grantee_id=:actor AND doc_id=:doc
                   AND action IN ('view',:action) AND effect='deny'
                   AND revoked_at IS NULL
                   AND (expiry IS NULL OR expiry>clock_timestamp())
            )
        """), {"actor": self.api.owner, "doc": processing_doc_id, "action": action}))

    async def _can_view(self, doc) -> bool:
        if await self.db.scalar(select(self.api.policy.is_super_admin())):
            return True
        if await self._has_doc_deny(doc["processing_doc_id"], "view"):
            return False
        if doc["confidential"] and not await self.db.scalar(
            select(self.api.policy.can_read_confidential())
        ):
            return False
        links = (await self.db.execute(text("""
            SELECT l.kb_id
              FROM v5_document_kb_links l
              JOIN v5_knowledge_bases kb ON kb.kb_id=l.kb_id
             WHERE l.document_id=:document AND l.state='active'
        """), {"document": doc["document_id"]})).mappings().all()
        for link in links:
            allowed = await self.db.scalar(
                select(KnowledgeBase.kb_id).where(
                    KnowledgeBase.kb_id == link["kb_id"],
                    self.api.policy.library("view"),
                )
            )
            if allowed:
                return True
        return False

    async def _owned_document(self, document_id: UUID, action: str):
        doc = (await self.db.execute(text("""
            SELECT * FROM v5_documents
             WHERE document_id=:document AND state='active'
             FOR UPDATE
        """), {"document": document_id})).mappings().one_or_none()
        if doc is None:
            raise DocumentNotFound(document_id)
        if not (doc["owner_id"] == self.api.owner
                or await self._has_doc_grant(doc["processing_doc_id"], action)):
            raise DocumentNotFound(document_id)
        return doc

    async def detail(self, document_id: UUID) -> DocumentDetailView:
        async with self.api.transaction(share_identity=True):
            return await self._detail(document_id)

    async def _detail(self, document_id: UUID) -> DocumentDetailView:
        doc = (await self.db.execute(text("""
            SELECT * FROM v5_documents
             WHERE document_id=:document AND state='active'
        """), {"document": document_id})).mappings().one_or_none()
        if doc is None or not await self._can_view(doc):
            raise DocumentNotFound(document_id)
        matrix = await self._matrix(doc)
        links = await self._links(doc)
        stale = any(cell.status != "processed" for cell in matrix.cells)
        return DocumentDetailView(
            document_id=doc["document_id"], name=doc["name"],
            extension=doc["extension"], mime_type=doc["mime_type"],
            size_bytes=doc["size_bytes"],
            latest_source_revision=doc["latest_source_revision"],
            updated_at=doc["updated_at"],
            status="stale" if stale else "normal",
            matrix=matrix, knowledge_bases=links,
        )

    async def _links(self, doc) -> list[KBLinkView]:
        rows = (await self.db.execute(
            select(
                KnowledgeBase.kb_id,
                KnowledgeBase.name,
                KnowledgeBase.slug,
                KnowledgeBase.visibility,
                DocumentKBLink.retrieval_enabled,
            )
            .select_from(DocumentKBLink)
            .join(KnowledgeBase, KnowledgeBase.kb_id == DocumentKBLink.kb_id)
            .where(
                DocumentKBLink.document_id == doc["document_id"],
                DocumentKBLink.state == "active",
                KnowledgeBase.state == "active",
                self.api.policy.library("view"),
            )
            .order_by(KnowledgeBase.name, KnowledgeBase.kb_id)
        )).mappings().all()
        result = []
        if not rows:
            return result
        _, settings = await load_chunking(self.db)
        policy = accept_chunking(settings)["cdp_native"]
        expected = {("cdp_native", item.identity) for item in await self._embedding_configs()}
        for row in rows:
            active = await self._formal_pairs(doc["processing_doc_id"], policy,
                                              doc["current_source_version_id"], row["kb_id"])
            missing = [
                pair for pair in expected
                if pair not in active
            ]
            result.append(KBLinkView(
                kb_id=row["kb_id"], name=row["name"] or row["slug"],
                slug=row["slug"], visibility=row["visibility"],
                retrieval_enabled=bool(row["retrieval_enabled"]),
                has_pending_update=bool(missing),
            ))
        return result

    async def _formal_pairs(self, processing_doc_id: UUID, policy, source_version_id: UUID,
                            kb_id: UUID | None = None) -> set[tuple[str, str]]:
        params: dict[str, Any] = {"doc": processing_doc_id}
        extra = ""
        if kb_id is not None:
            extra = " AND iv.kb_id=:kb"
            params["kb"] = kb_id
        rows = (await self.db.execute(text("""
            SELECT b.build_id,r.embedding_id,iv.index_version_id,
                   ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
                   ba.snapshot->'compute'->'model'->>'strategy_rev' AS strategy_revision,
                   ba.snapshot->'compute'->'options' AS build_options,
                   ba.implementation_rev,ea.snapshot->'compute'->'source'->'projection' AS projection,
                   r.model_identity,r.vector_space,r.dimension,r.metric,
                   b.markdown_id,mv.source_version_id,sv.revision AS source_revision,
                   iv.kb_id AS binding_kb_id,iv.state
              FROM v5_index_current_versions c
              JOIN v5_dense_index_versions iv ON iv.index_version_id=c.index_version_id
                   AND iv.state='current'
              JOIN v5_index_version_resources r ON r.index_version_id=iv.index_version_id
              JOIN v5_artifacts ba ON ba.artifact_id=r.build_id AND ba.doc_id=r.doc_id
              JOIN v5_artifacts ea ON ea.artifact_id=r.embedding_id AND ea.doc_id=r.doc_id
              JOIN v5_chunk_builds b ON b.build_id=r.build_id AND b.doc_id=r.doc_id
              LEFT JOIN v5_document_markdown_versions mv
                     ON mv.document_id=(SELECT document_id FROM v5_documents
                                        WHERE processing_doc_id=:doc)
                    AND mv.markdown_id=b.markdown_id
              LEFT JOIN v5_document_source_versions sv
                     ON sv.source_version_id=mv.source_version_id
             WHERE r.doc_id=:doc
        """ + extra), params)).mappings().all()
        configs = await self._embedding_configs()
        result = set()
        for row in rows:
            strategy = row["strategy_id"]
            if row["source_version_id"] != source_version_id or not _current_rules(row, policy):
                continue
            for config in configs:
                if _match_embedding(
                    config, row["model_identity"] or {}, row["vector_space"] or {},
                    row["dimension"], row["metric"],
                ):
                    result.add((strategy, config.identity))
        return result

    async def _matrix(self, doc) -> ProcessingMatrixView:
        source = (await self.db.execute(text("""
            SELECT source_version_id,revision
              FROM v5_document_source_versions
             WHERE source_version_id=:source
        """), {"source": doc["current_source_version_id"]})).mappings().one()
        configs = await self._embedding_configs()
        _, settings = await load_chunking(self.db)
        policy = accept_chunking(settings)["cdp_native"]
        links = (await self.db.execute(text("""
            SELECT kb_id FROM v5_document_kb_links
             WHERE document_id=:document AND state='active'
        """), {"document": doc["document_id"]})).scalars().all()
        by_link = {
            kb: await self._formal_pairs(doc["processing_doc_id"], policy, source["source_version_id"], kb)
            for kb in links
        }
        formal_rows = await self._formal_resource_rows(doc["processing_doc_id"])
        historical = await self._historical_resource_rows(doc["processing_doc_id"])
        cells = []
        for chunker in _strategy_configs(candidates(settings)):
            for config in configs:
                pair = (chunker.strategy_id, config.identity)
                effective_row = await self._effective_cell_row(
                    formal_rows, pair, doc["current_source_version_id"], policy,
                )
                linked_ready = all(pair in pairs for pairs in by_link.values())
                if effective_row is not None and linked_ready:
                    status = "processed"
                elif await self._has_historical(historical, pair, config):
                    status = "stale"
                else:
                    status = "unprocessed"
                cells.append(MatrixCellView(
                    chunker_id=chunker.strategy_id,
                    chunker_revision=chunker.strategy_revision,
                    embedding_identity=config.identity,
                    status=status,
                    build_id=effective_row["build_id"] if effective_row else None,
                    embedding_id=effective_row["embedding_id"] if effective_row else None,
                    effective_index_version_id=(
                        effective_row["index_version_id"] if effective_row else None
                    ),
                    source_revision=(
                        effective_row["source_revision"] if effective_row else None
                    ),
                ))
        return ProcessingMatrixView(
            source_version_id=doc["current_source_version_id"],
            source_revision=doc["latest_source_revision"],
            cells=cells,
        )

    async def _formal_resource_rows(self, processing_doc_id: UUID):
        return (await self.db.execute(text("""
            SELECT r.*,iv.index_version_id,iv.kb_id AS binding_kb_id,iv.state,
                   ba.snapshot->'compute'->'options' AS build_options,
                   b.markdown_id,ba.implementation_rev,ea.snapshot->'compute'->'source'->'projection' AS projection,
                   ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
                   ba.snapshot->'compute'->'model'->>'strategy_rev' AS strategy_revision,
                   mv.source_version_id,sv.revision AS source_revision
              FROM v5_index_current_versions c
              JOIN v5_dense_index_versions iv ON iv.index_version_id=c.index_version_id
                   AND iv.state='current'
              JOIN v5_index_version_resources r ON r.index_version_id=iv.index_version_id
              JOIN v5_chunk_builds b ON b.build_id=r.build_id AND b.doc_id=r.doc_id
              JOIN v5_artifacts ba ON ba.artifact_id=r.build_id AND ba.doc_id=r.doc_id
              JOIN v5_artifacts ea ON ea.artifact_id=r.embedding_id AND ea.doc_id=r.doc_id
              LEFT JOIN v5_document_markdown_versions mv ON mv.markdown_id=b.markdown_id
              LEFT JOIN v5_document_source_versions sv ON sv.source_version_id=mv.source_version_id
             WHERE r.doc_id=:doc
              ORDER BY c.switched_at DESC,r.build_id,r.embedding_id
        """), {"doc": processing_doc_id})).mappings().all()

    async def _historical_resource_rows(self, processing_doc_id: UUID):
        return (await self.db.execute(text("""
            SELECT r.*,iv.index_version_id,iv.kb_id AS binding_kb_id,iv.state,
                   b.markdown_id,
                   ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
                   mv.source_version_id,sv.revision AS source_revision
              FROM v5_dense_index_versions iv
              JOIN v5_index_version_resources r ON r.index_version_id=iv.index_version_id
              JOIN v5_chunk_builds b ON b.build_id=r.build_id AND b.doc_id=r.doc_id
              JOIN v5_artifacts ba ON ba.artifact_id=r.build_id AND ba.doc_id=r.doc_id
              LEFT JOIN v5_document_markdown_versions mv ON mv.markdown_id=b.markdown_id
              LEFT JOIN v5_document_source_versions sv ON sv.source_version_id=mv.source_version_id
             WHERE r.doc_id=:doc
        """), {"doc": processing_doc_id})).mappings().all()

    async def _effective_cell_row(self, rows, pair, current_source: UUID, policy):
        configs = {item.identity: item for item in await self._embedding_configs()}
        matches = [
            row for row in rows
            if row["strategy_id"] == pair[0] and _current_rules(row, policy)
            and row["source_version_id"] == current_source
            and pair[1] in configs
            and _match_embedding(
                configs[pair[1]], row["model_identity"] or {}, row["vector_space"] or {},
                row["dimension"], row["metric"],
            )
        ]
        return matches[0] if matches else None

    async def _has_historical(self, rows, pair, config) -> bool:
        return any(
            row["strategy_id"] == pair[0]
            and _match_embedding(
                config, row["model_identity"] or {}, row["vector_space"] or {},
                row["dimension"], row["metric"],
            )
            for row in rows
        )

    async def source_versions(self, document_id: UUID) -> list[SourceVersionView]:
        async with self.api.transaction(share_identity=True):
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents WHERE document_id=:document AND state='active'
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_view(doc):
                raise DocumentNotFound(document_id)
            rows = (await self.db.execute(text("""
                SELECT * FROM v5_document_source_versions
                 WHERE document_id=:document ORDER BY revision DESC
            """), {"document": document_id})).mappings().all()
            return [
                SourceVersionView(
                    source_version_id=row["source_version_id"], revision=row["revision"],
                    filename=row["filename"], extension=row["extension"],
                    mime_type=row["mime_type"], size_bytes=row["size_bytes"],
                    sha256=bytes(row["sha256"]).hex(), created_at=row["created_at"],
                    current=row["source_version_id"] == doc["current_source_version_id"],
                )
                for row in rows
            ]

    async def source_content(self, document_id: UUID, source_version_id: UUID) -> tuple[dict, bytes]:
        async with self.api.transaction(share_identity=True):
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents WHERE document_id=:document AND state='active'
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_view(doc):
                raise DocumentNotFound(document_id)
            row = (await self.db.execute(text("""
                SELECT s.*,o.backend,o.object_key,o.object_version
                  FROM v5_document_source_versions s
                  JOIN contents c ON c.content_id=s.content_id
                  JOIN stored_objects o ON o.object_id=c.object_id
                     AND o.generation=c.generation
                 WHERE s.document_id=:document AND s.source_version_id=:source
                   AND o.state='live'
            """), {"document": document_id, "source": source_version_id})).mappings().one_or_none()
            if row is None:
                raise DocumentNotFound(source_version_id)
            raw = await self.blobs.read_bytes_async(
                row["backend"],
                row["object_key"],
                expected_sha256=bytes(row["sha256"]),
                expected_size=row["size_bytes"],
            )
            metadata = {
                "filename": row["filename"], "extension": row["extension"],
                "mime_type": row["mime_type"], "source_version_id": str(source_version_id),
            }
            return metadata, raw

    async def markdown_versions(self, document_id: UUID, *,
                                source_version_id: UUID | None = None) -> list[MarkdownVersionView]:
        async with self.api.transaction(share_identity=True):
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents WHERE document_id=:document AND state='active'
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_view(doc):
                raise DocumentNotFound(document_id)
            params = {"document": document_id}
            extra = ""
            if source_version_id is not None:
                extra = " AND mv.source_version_id=:source"
                params["source"] = source_version_id
            rows = (await self.db.execute(text("""
                SELECT mv.markdown_id,mv.source_version_id,sv.revision,mv.markdown_kind,
                       mv.created_at
                  FROM v5_document_markdown_versions mv
                  JOIN v5_document_source_versions sv
                    ON sv.document_id=mv.document_id
                   AND sv.source_version_id=mv.source_version_id
                 WHERE mv.document_id=:document
            """ + extra + " ORDER BY sv.revision DESC,mv.created_at DESC"), params)).mappings().all()
            return [
                MarkdownVersionView(
                    markdown_id=row["markdown_id"],
                    source_version_id=row["source_version_id"],
                    source_revision=row["revision"], kind=row["markdown_kind"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    async def markdown_content(self, document_id: UUID, markdown_id: UUID) -> tuple[dict, str]:
        async with self.api.transaction(share_identity=True):
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents WHERE document_id=:document AND state='active'
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_view(doc):
                raise DocumentNotFound(document_id)
            row = (await self.db.execute(text("""
                SELECT mv.source_version_id,sv.revision,a.object_id,a.generation,
                       o.backend,o.object_key
                  FROM v5_document_markdown_versions mv
                  JOIN v5_document_source_versions sv
                    ON sv.source_version_id=mv.source_version_id
                  JOIN v5_artifacts a ON a.artifact_id=mv.markdown_id
                  JOIN stored_objects o ON o.object_id=a.object_id AND o.generation=a.generation
                 WHERE mv.document_id=:document AND mv.markdown_id=:markdown
                   AND o.state='live'
            """), {"document": document_id, "markdown": markdown_id})).mappings().one_or_none()
            if row is None:
                raise DocumentNotFound(markdown_id)
            path = self.blobs.path_for(row["backend"], row["object_key"])
            if path.suffix.lower() in (".md", ".txt"):
                return {
                    "source_version_id": str(row["source_version_id"]),
                    "source_revision": row["revision"],
                }, path.read_text(encoding="utf-8")
            from types import SimpleNamespace
            from app.repositories import versions
            from app.services.parse_bundle import Bundles

            artifact = (await self.db.execute(text("""
                SELECT object_key,checksum,size FROM stored_objects
                 WHERE object_id=:object AND generation=:generation
            """), {"object": row["object_id"], "generation": row["generation"]})).mappings().one()
            raw, proof = versions.read(Bundles(self.api.store), SimpleNamespace(
                object_key=artifact["object_key"],
                checksum=bytes(artifact["checksum"]),
                size=artifact["size"],
            ))
            proof.check()
            node = SimpleNamespace(id=markdown_id, data=raw)
            markdown, _, _ = versions.unpack(node)
            return {
                "source_version_id": str(row["source_version_id"]),
                "source_revision": row["revision"],
            }, markdown

    async def chunks(self, document_id: UUID, *, chunker_id: str, build_id: UUID | None = None,
                     cursor: int | None = None, page_size: int = 50) -> ChunkPage:
        if not 1 <= page_size <= 100:
            raise ValueError("page_size must be in [1,100]")
        async with self.api.transaction(share_identity=True):
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents WHERE document_id=:document AND state='active'
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_view(doc):
                raise DocumentNotFound(document_id)
            if build_id is None:
                from app.services.document_lineage import effective_builds
                heads = await effective_builds(
                    self.db, document_id=document_id, processing_doc_id=doc["processing_doc_id"],
                    source_version_id=doc["current_source_version_id"], strategy_id=chunker_id,
                )
                if not heads:
                    return ChunkPage(items=[], total=0, next_cursor=None, stale=True)
                build_id = heads[0].build_id
            rows = await self._formal_resource_rows(doc["processing_doc_id"])
            candidates = [row for row in rows if row["strategy_id"] == chunker_id
                          and (not build_id or row["build_id"] == build_id)]
            if candidates:
                selected = candidates[0]
            else:
                selected = (await self.db.execute(text("""
                    SELECT b.build_id, b.markdown_id,
                           ba.snapshot->'compute'->'model'->>'strategy_id' AS strategy_id,
                           COALESCE(
                               ba.snapshot->'compute'->'model'->>'strategy_rev',
                               b.strategy_rev
                           ) AS strategy_revision,
                           CAST(NULL AS uuid) AS index_version_id
                      FROM v5_chunk_builds b
                      JOIN v5_artifacts ba ON ba.artifact_id=b.build_id AND ba.doc_id=b.doc_id
                     WHERE b.doc_id=:doc
                       AND ba.snapshot->'compute'->'model'->>'strategy_id'=:strategy
                       AND ba.state='verified' AND (CAST(:selected AS uuid) IS NULL OR b.build_id=CAST(:selected AS uuid))
                     ORDER BY ba.verified_at DESC NULLS LAST, b.build_id DESC
                     LIMIT 1
                """), {"doc": doc["processing_doc_id"], "strategy": chunker_id, "selected": build_id})).mappings().one_or_none()
                if selected is None:
                    return ChunkPage(items=[], total=0, next_cursor=None, stale=True)
            source_row = (await self.db.execute(text("""
                SELECT sv.source_version_id,sv.extension FROM v5_document_markdown_versions mv
                JOIN v5_document_source_versions sv USING(document_id,source_version_id)
                WHERE mv.document_id=:document AND mv.markdown_id=:markdown
            """), {"document": document_id, "markdown": selected["markdown_id"]})).one_or_none()
            markdown_source = source_row.source_version_id if source_row else None
            stale = markdown_source != doc["current_source_version_id"]
            after = -1 if cursor is None else cursor
            chunks = (await self.db.execute(text("""
                SELECT c.*,a.snapshot->'compute'->'options' AS params FROM v5_chunks c
                  JOIN v5_artifacts a ON a.artifact_id=c.build_id AND a.state='verified'
                 WHERE c.build_id=:build AND seq>:after
                 ORDER BY seq LIMIT :limit
            """), {
                "build": selected["build_id"], "after": after, "limit": page_size + 1,
            })).mappings().all()
            more = len(chunks) > page_size
            chunks = chunks[:page_size]
            items = [
                ChunkView(
                    seq=row["seq"], chunk_id=row["chunk_id"], text=row["text"],
                    metadata=row.get("metadata") or {}, span=row["span"], params=row["params"],
                    markdown_id=selected["markdown_id"], source_version_id=markdown_source,
                    source_extension=source_row.extension if source_row else None,
                    build_id=selected["build_id"],
                    strategy_id=selected["strategy_id"],
                    strategy_revision=selected["strategy_revision"],
                    index_version_id=selected["index_version_id"], stale=stale,
                )
                for row in chunks
            ]
            return ChunkPage(
                items=items,
                total=await self.db.scalar(text("""
                    SELECT count(*) FROM v5_chunks WHERE build_id=:build
                """), {"build": selected["build_id"]}),
                next_cursor=items[-1].seq if more and items else None,
                stale=stale,
            )

    async def history(self, document_id: UUID) -> list[ProcessingHistoryEvent]:
        async with self.api.transaction(share_identity=True):
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents WHERE document_id=:document AND state='active'
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_view(doc):
                raise DocumentNotFound(document_id)
            events: list[ProcessingHistoryEvent] = []
            sources = (await self.db.execute(text("""
                SELECT * FROM v5_document_source_versions
                 WHERE document_id=:document ORDER BY revision
            """), {"document": document_id})).mappings().all()
            for source in sources:
                events.append(ProcessingHistoryEvent(
                    event_id=f"source:{source['source_version_id']}", kind="source_version",
                    state="succeeded", created_at=source["created_at"],
                    detail={"revision": source["revision"], "filename": source["filename"]},
                ))
            entries = (await self.db.execute(text("""
                SELECT * FROM v5_document_processing_entries
                 WHERE document_id=:document ORDER BY created_at
            """), {"document": document_id})).mappings().all()
            for entry in entries:
                events.append(ProcessingHistoryEvent(
                    event_id=f"entry:{entry['entry_id']}", kind=entry["kind"],
                    state=entry["state"], created_at=entry["created_at"],
                    detail=entry["details"] or {},
                ))
            runs = (await self.db.execute(text("""
                SELECT r.*,s.stage_id,s.step,s.state AS stage_state,
                       a.attempt_id,a.state AS attempt_state,a.error_code
                  FROM v5_runs r
                  LEFT JOIN v5_stages s USING(run_id)
                  LEFT JOIN v5_attempts a ON a.stage_id=s.stage_id
                 WHERE r.doc_id=:doc ORDER BY r.created_at,s.step,a.fencing_token
            """), {"doc": doc["processing_doc_id"]})).mappings().all()
            for run in runs:
                events.append(ProcessingHistoryEvent(
                    event_id=f"run:{run['run_id']}:{run['stage_id']}:"
                             f"{run['attempt_id'] or 'none'}",
                    kind=run["step"] or "run", state=run["attempt_state"]
                    or run["stage_state"] or run["run_state"],
                    created_at=run["created_at"],
                    parent_id=f"run:{run['run_id']}",
                    detail={
                        "run_state": run["run_state"],
                        "stage_state": run["stage_state"],
                        "error": run["error_code"],
                        "retry": bool((run["attempt_count"] or 0) > 1),
                    },
                ))
            events.sort(key=lambda item: item.created_at)
            return events

    async def link_kb(self, document_id: UUID, kb_id: UUID) -> None:
        async with self.api.transaction():
            kb_allowed = await self.db.scalar(
                select(KnowledgeBase.kb_id).where(
                    KnowledgeBase.kb_id == kb_id,
                    self.api.policy.library("add"),
                )
            )
            if not kb_allowed:
                raise DocumentNotFound(kb_id)
            document_exists = await self.db.scalar(text("""
                SELECT document_id FROM v5_documents
                 WHERE document_id=:document AND state='active'
                 FOR UPDATE
            """), {"document": document_id})
            if document_exists is None:
                raise DocumentNotFound(document_id)
            super_admin = bool(await self.db.scalar(
                select(self.api.policy.is_super_admin())
            ))
            if not super_admin:
                other_links = await self.db.scalar(text("""
                    SELECT EXISTS(
                        SELECT 1 FROM v5_document_kb_links
                         WHERE document_id=:document
                           AND state='active' AND kb_id<>:kb
                    )
                """), {"document": document_id, "kb": kb_id})
                already_linked = await self.db.scalar(text("""
                    SELECT EXISTS(
                        SELECT 1 FROM v5_document_kb_links
                         WHERE document_id=:document
                           AND state='active' AND kb_id=:kb
                    )
                """), {"document": document_id, "kb": kb_id})
                if other_links or not already_linked:
                    raise DocumentNotFound(document_id)
            await self.db.execute(text("""
                INSERT INTO v5_document_kb_links(
                    document_id,kb_id,added_by,state,created_at
                ) VALUES(:document,:kb,:actor,'active',clock_timestamp())
                ON CONFLICT(document_id,kb_id)
                DO UPDATE SET state='active',retrieval_enabled=true
            """), {
                "document": document_id, "kb": kb_id, "actor": self.api.owner,
            })
            await self.db.execute(text("""
                UPDATE v5_knowledge_bases
                   SET updated_at=clock_timestamp(),rev=rev+1,
                       policy_epoch=policy_epoch+1
                 WHERE kb_id=:kb
            """), {"kb": kb_id})

    async def unlink_kb(self, document_id: UUID, kb_id: UUID) -> None:
        async with self.api.transaction():
            kb_allowed = await self.db.scalar(
                select(KnowledgeBase.kb_id).where(
                    KnowledgeBase.kb_id == kb_id,
                    self.api.policy.library("add"),
                )
            )
            if not kb_allowed:
                raise DocumentNotFound(kb_id)
            document_exists = await self.db.scalar(text("""
                SELECT document_id FROM v5_documents
                 WHERE document_id=:document AND state='active'
                 FOR UPDATE
            """), {"document": document_id})
            if document_exists is None:
                raise DocumentNotFound(document_id)
            result = await self.db.execute(text("""
                UPDATE v5_document_kb_links SET state='removing'
                 WHERE document_id=:document AND kb_id=:kb AND state='active'
            """), {"document": document_id, "kb": kb_id})
            if result.rowcount != 1:
                raise DocumentNotFound(document_id)
            await self.db.execute(text("""
                UPDATE v5_knowledge_bases
                   SET updated_at=clock_timestamp(),rev=rev+1,
                       policy_epoch=policy_epoch+1
                 WHERE kb_id=:kb
            """), {"kb": kb_id})
