"""Single V5 document authorization and context-resolution entry point."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import exists, func, literal_column, select, text

from app.services import document_ai_read as cards, processing_defaults as flow
from app.models.document_management import (
    Document as V5Document,
    DocumentKBLink,
)
from app.models.knowledge import KnowledgeBase
from app.services.document_stages import get_max_open_stage


# Correlate one current title with each ACL-filtered row. Joining the history
# directly to the link set would multiply counts and shift page boundaries.
_TITLE_SOURCE = f"FROM v5_documents d {cards.TITLE_JOIN} WHERE d.document_id=v5_documents.document_id"
_DISPLAY_TITLE = literal_column(f"(SELECT {cards.TITLE} {_TITLE_SOURCE})").label("display_title")


def _matches_title(query: str):
    return text(f"EXISTS (SELECT 1 {_TITLE_SOURCE} AND {cards.SEARCH})").bindparams(query=f"%{query}%")


class DocumentContextRequired(RuntimeError):
    pass


class GlobalDocumentAccessDenied(RuntimeError):
    pass


class DocumentWriteDenied(RuntimeError):
    pass


@dataclass(frozen=True)
class DocumentContext:
    document_id: UUID
    kb_id: UUID | None
    is_super_admin: bool
    can_manage: bool
    can_manage_confidentiality: bool
    can_delete: bool


class DocumentAccessService:
    """Resolve access from the current principal, KB predicate and active link.

    Ownership and document allows cannot grant access. Explicit document denials apply.
    """

    def __init__(self, api):
        self.api = api
        self.db = api.db
        self.actor = api.owner
        self.policy = api.policy

    async def is_super_admin(self) -> bool:
        return bool(await self.db.scalar(select(self.policy.is_super_admin())))

    async def can_manage_document_confidentiality(self) -> bool:
        return bool(await self.db.scalar(select(self.policy.can_read_confidential())))

    async def _document(self, document_id: UUID):
        return (await self.db.execute(text("""
            SELECT document_id,processing_doc_id,owner_id,name,extension,mime_type,
                   size_bytes,latest_source_revision,current_source_version_id,
                   confidential,state,updated_at,rev
              FROM v5_documents
             WHERE document_id=:document AND state='active'
        """), {"document": document_id})).mappings().one_or_none()

    async def require_super_admin(self) -> None:
        if not await self.is_super_admin():
            raise GlobalDocumentAccessDenied("SUPER_ADMIN required")

    async def resolve_document_context(
        self,
        document_id: UUID,
        kb_id: UUID | None,
        *,
        action: str = "view",
        lock: bool = False,
    ) -> tuple[dict[str, Any], DocumentContext]:
        if action not in {"view", "manage", "search"}:
            raise ValueError("unsupported document action")
        super_admin = await self.is_super_admin()
        if super_admin:
            if lock:
                await self.db.execute(text(
                    "SELECT document_id FROM v5_documents "
                    "WHERE document_id=:document FOR UPDATE"
                ), {"document": document_id})
            doc = await self._document(document_id)
            if doc is None:
                raise LookupError(document_id)
            confidentiality = await self.can_manage_document_confidentiality()
            return doc, DocumentContext(
                document_id=document_id,
                kb_id=kb_id,
                is_super_admin=True,
                can_manage=True,
                can_manage_confidentiality=confidentiality,
                can_delete=True,
            )
        if kb_id is None:
            raise DocumentContextRequired("kb_id is required for non-SUPER_ADMIN access")
        kb_action = "add" if action == "manage" else "view"
        confidential_visible = (
            V5Document.confidential.is_(False) | self.policy.can_read_confidential()
        )
        statement = (
            select(V5Document)
            .join(DocumentKBLink, DocumentKBLink.document_id == V5Document.document_id)
            .join(KnowledgeBase, KnowledgeBase.kb_id == DocumentKBLink.kb_id)
            .where(
                V5Document.document_id == document_id,
                V5Document.state == "active",
                DocumentKBLink.kb_id == kb_id,
                DocumentKBLink.state == "active",
                self.policy.library_search() if action == "search" else self.policy.library(kb_action),
                confidential_visible,
            )
        )
        if lock:
            statement = statement.with_for_update()
        model = await self.db.scalar(statement)
        if model is None:
            raise LookupError(document_id)
        if await self.db.scalar(text("""
            SELECT EXISTS(SELECT FROM resource_grants WHERE grantee_id=:actor AND doc_id=:doc
                AND action IN ('view',:action) AND effect='deny' AND revoked_at IS NULL
                AND (expiry IS NULL OR expiry>clock_timestamp()))
        """), {"actor": self.policy.actor, "doc": model.processing_doc_id, "action": action}):
            raise LookupError(document_id)
        doc = (await self.db.execute(text("""
            SELECT document_id,processing_doc_id,owner_id,name,extension,mime_type,
                   size_bytes,latest_source_revision,current_source_version_id,
                   confidential,state,updated_at,rev
              FROM v5_documents WHERE document_id=:document
        """), {"document": document_id})).mappings().one()
        confidentiality = await self.can_manage_document_confidentiality()
        return doc, DocumentContext(
            document_id=document_id,
            kb_id=kb_id,
            is_super_admin=False,
            can_manage=action == "manage" and model is not None,
            can_manage_confidentiality=confidentiality,
            can_delete=False,
        )

    async def can_view_document(
        self, document_id: UUID, kb_id: UUID | None,
    ) -> bool:
        try:
            await self.resolve_document_context(document_id, kb_id, action="view")
            return True
        except (LookupError, DocumentContextRequired):
            return False

    async def can_manage_document(
        self, document_id: UUID, kb_id: UUID | None,
    ) -> bool:
        try:
            await self.resolve_document_context(document_id, kb_id, action="manage")
            return True
        except (LookupError, DocumentContextRequired):
            return False

    async def _links(self, document_id: UUID, *, complete: bool) -> list[dict[str, Any]]:
        if not complete:
            return []
        return [dict(row) for row in (await self.db.execute(text("""
            SELECT k.kb_id,k.name,k.slug,k.visibility,k.confidential AS kb_confidential,
                   k.state,l.retrieval_enabled
              FROM v5_document_kb_links l
              JOIN v5_knowledge_bases k ON k.kb_id=l.kb_id
             WHERE l.document_id=:document AND l.state='active'
             ORDER BY k.name,k.kb_id
        """), {"document": document_id})).mappings().all()]

    async def _detail(self, doc, context: DocumentContext) -> dict[str, Any]:
        source = None
        if doc["current_source_version_id"] is not None:
            source = (await self.db.execute(text("""
                SELECT source_version_id,revision,filename,extension,mime_type,
                       size_bytes,sha256,target_stage,created_at,true AS current
                  FROM v5_document_source_versions
                 WHERE document_id=:document AND source_version_id=:source
            """), {
                "document": doc["document_id"],
                "source": doc["current_source_version_id"],
            })).mappings().one_or_none()
        links = await self._links(doc["document_id"], complete=context.is_super_admin)
        source_view = None
        if source:
            source_view = dict(source)
            source_view["sha256"] = bytes(source_view["sha256"]).hex()
        manage = context.can_manage and await self.can_manage_all_active_kbs(doc["document_id"])
        ai_info = cards.info(await cards.projection(self.db, doc["document_id"]), manage=manage)
        if ai_info["can_generate"]:
            ai_info["can_generate"] = await cards.can_process(
                self.api, doc["document_id"], super_admin=context.is_super_admin,
            )
        return {
            "document_id": doc["document_id"],
            "display_title": ai_info["title"] or doc["name"] or (source_view or {}).get("filename"),
            "ai_info": ai_info,
            "name": doc["name"],
            "extension": doc["extension"],
            "mime_type": doc["mime_type"],
            "size_bytes": doc["size_bytes"],
            "confidential": bool(doc["confidential"]),
            "latest_source_revision": doc["latest_source_revision"],
            "updated_at": doc["updated_at"],
            "upload_state": "uploaded",
            "upload_status": "原始文件已上传，等待后续处理",
            "current_source": source_view,
            "knowledge_bases": links,
            "permissions": {
                "can_manage": context.can_manage,
                "can_manage_confidentiality": (
                    context.can_manage and context.can_manage_confidentiality
                ),
                "can_delete": context.can_delete,
                "can_update_embedding": manage,
            },
        }

    async def workspace(
        self, document_id: UUID, kb_id: UUID | None,
    ) -> dict[str, Any]:
        doc, context = await self.resolve_document_context(
            document_id, kb_id, action="view",
        )
        if context.is_super_admin:
            context = DocumentContext(
                document_id=context.document_id,
                kb_id=context.kb_id,
                is_super_admin=True,
                can_manage=True,
                can_manage_confidentiality=context.can_manage_confidentiality,
                can_delete=True,
            )
        else:
            try:
                _, managed = await self.resolve_document_context(
                    document_id, kb_id, action="manage",
                )
                context = DocumentContext(
                    document_id=context.document_id,
                    kb_id=context.kb_id,
                    is_super_admin=False,
                    can_manage=managed.can_manage,
                    can_manage_confidentiality=managed.can_manage_confidentiality,
                    can_delete=False,
                )
            except LookupError:
                pass
        return await self._detail(doc, context)

    @staticmethod
    def _card(row) -> dict[str, Any]:
        item = {
            "document_id": row["document_id"],
            "name": row["name"],
            "display_title": row.get("display_title") or row["name"],
            "extension": row["extension"],
            "size_bytes": row["size_bytes"],
            "confidential": bool(row["confidential"]),
            "latest_source_revision": row["latest_source_revision"],
            "updated_at": row["updated_at"],
            "upload_state": "uploaded",
            "linked_kb_count": int(row.get("linked_kb_count") or 0),
        }
        if "retrieval_enabled" in row:
            item["retrieval_enabled"] = bool(row["retrieval_enabled"])
        return item

    async def list_global_documents(
        self, *, limit: int, offset: int, query: str | None,
        linkage: str | None, confidential: bool | None,
    ) -> dict[str, Any]:
        await self.require_super_admin()
        clauses = ["d.state='active'"]
        params: dict[str, Any] = {}
        if query:
            clauses.append(cards.SEARCH)
            params["query"] = f"%{query}%"
        if linkage == "unlinked":
            clauses.append(
                "NOT EXISTS (SELECT 1 FROM v5_document_kb_links l "
                "WHERE l.document_id=d.document_id AND l.state='active')"
            )
        if confidential is not None:
            clauses.append("d.confidential=:confidential")
            params["confidential"] = confidential
        where = " AND ".join(clauses)
        total = int(await self.db.scalar(text(
            f"SELECT count(*) FROM v5_documents d {cards.TITLE_JOIN if query else ''} WHERE {where}"
        ), params))
        params.update(limit=limit, offset=offset)
        rows = (await self.db.execute(text(f"""
            SELECT d.document_id,d.name,{cards.TITLE} AS display_title,d.extension,d.size_bytes,d.confidential,
                   d.latest_source_revision,d.updated_at,
                   (SELECT count(*) FROM v5_document_kb_links l
                     WHERE l.document_id=d.document_id AND l.state='active') AS linked_kb_count
              FROM v5_documents d
              {cards.TITLE_JOIN}
             WHERE {where}
             ORDER BY d.updated_at DESC,d.document_id
             LIMIT :limit OFFSET :offset
        """), params)).mappings().all()
        return {"items": [self._card(row) for row in rows], "total": total}

    async def list_kb_documents(
        self, kb_id: UUID, *, limit: int, offset: int, query: str | None,
        extension: str | None, confidential: bool | None,
    ) -> dict[str, Any]:
        accessible = await self.db.scalar(
            select(KnowledgeBase.kb_id).where(
                KnowledgeBase.kb_id == kb_id,
                self.policy.library("view"),
            )
        )
        if accessible is None:
            raise LookupError(kb_id)
        doc = V5Document
        statement = self.visible_links([kb_id])
        if query:
            statement = statement.where(_matches_title(query))
        if extension:
            statement = statement.where(doc.extension == extension)
        if confidential is not None:
            statement = statement.where(doc.confidential == confidential)
        total = await self.db.scalar(statement.with_only_columns(func.count(doc.document_id.distinct())))
        page = statement.with_only_columns(
            doc.document_id, doc.name, _DISPLAY_TITLE, doc.extension, doc.size_bytes, doc.confidential,
            doc.latest_source_revision, doc.updated_at, DocumentKBLink.retrieval_enabled,
        ).order_by(doc.updated_at.desc(), doc.document_id).offset(offset).limit(limit)
        rows = (await self.db.execute(page)).mappings()
        return {"items": [self._card(dict(row, linked_kb_count=0)) for row in rows], "total": total}

    def visible_links(self, kb_ids, *, search=False):
        """Shared list/count/hand-off projection. Keep each document in its own KB context."""
        link, doc, kb = DocumentKBLink, V5Document, KnowledgeBase
        stmt = (select(link.kb_id, doc.document_id)
                .select_from(link)
                .join(doc, doc.document_id == link.document_id)
                .join(kb, kb.kb_id == link.kb_id)
                .where(link.kb_id.in_(kb_ids), link.state == "active",
                       self.policy.library_search() if search else self.policy.library("view"),
                       self.policy.linked_document(doc, search=search)))
        return stmt.where(link.retrieval_enabled) if search else stmt

    async def document_inventory(self, kb_ids, *, search=False):
        """Group only authorized IDs. Retain those IDs privately for delivery and history ACLs."""
        if not kb_ids:
            return {}
        links = self.visible_links(kb_ids, search=search)
        grouped = links.with_only_columns(
            DocumentKBLink.kb_id, func.array_agg(V5Document.document_id.distinct())
        ).group_by(DocumentKBLink.kb_id)
        groups = dict((await self.db.execute(grouped)).all())
        if search and groups:
            from app.services.retrieval_console import RetrievalConsoleService
            pairs = await RetrievalConsoleService(self.api).searchable_pairs(list(groups))
            return {kb: [doc for doc in ids if (kb, doc) in pairs] for kb, ids in groups.items()}
        return groups

    async def _require_manageable_kb(self, kb_id: UUID) -> None:
        allowed = await self.db.scalar(
            select(KnowledgeBase.kb_id).where(
                KnowledgeBase.kb_id == kb_id,
                self.policy.library("add"),
            )
        )
        if allowed is None:
            if getattr(getattr(self.api, "actor", None), "role", None) == "USER":
                raise DocumentWriteDenied("document association requires an administrator")
            raise LookupError(kb_id)

    async def require_linkable_document(
        self,
        document_id: UUID,
        kb_id: UUID,
        *,
        lock: bool = False,
    ) -> dict[str, Any]:
        await self._require_manageable_kb(kb_id)
        if lock:
            await self.db.execute(text("""
                SELECT document_id FROM v5_documents
                 WHERE document_id=:document AND state='active'
                 FOR UPDATE
            """), {"document": document_id})
        doc = await self._document(document_id)
        if doc is None:
            raise LookupError(document_id)
        if await self.is_super_admin():
            return doc
        if doc["confidential"] and not await self.can_manage_document_confidentiality():
            raise LookupError(document_id)
        manageable_kb_ids = select(KnowledgeBase.kb_id).where(
            self.policy.library("add")
        )
        active_links = (
            DocumentKBLink.document_id == document_id,
            DocumentKBLink.state == "active",
        )
        total_links = int(await self.db.scalar(
            select(func.count())
            .select_from(DocumentKBLink)
            .where(*active_links)
        ) or 0)
        manageable_links = int(await self.db.scalar(
            select(func.count())
            .select_from(DocumentKBLink)
            .where(
                *active_links,
                DocumentKBLink.kb_id.in_(manageable_kb_ids),
            )
        ) or 0)
        # ADMIN may share only documents already fully contained in their own
        # manageable KB scope. Unlinked and cross-administrator documents fail
        # closed; SUPER_ADMIN remains the global reassignment entry point.
        if total_links == 0 or manageable_links != total_links:
            raise LookupError(document_id)
        return doc

    async def list_document_candidates(
        self,
        kb_id: UUID,
        *,
        limit: int,
        offset: int,
        query: str | None,
        extension: str | None,
    ) -> dict[str, Any]:
        await self._require_manageable_kb(kb_id)
        conditions = [
            V5Document.state == "active",
            ~exists(
                select(DocumentKBLink.kb_id).where(
                    DocumentKBLink.document_id == V5Document.document_id,
                    DocumentKBLink.kb_id == kb_id,
                    DocumentKBLink.state == "active",
                )
            ),
        ]
        if query:
            conditions.append(_matches_title(query))
        if extension:
            conditions.append(V5Document.extension == extension)
        if not await self.is_super_admin():
            manageable_kb_ids = select(KnowledgeBase.kb_id).where(
                self.policy.library("add")
            )
            conditions.append(text(cards.DENIES.replace("d.processing_doc_id", "v5_documents.processing_doc_id"))
                              .bindparams(actor=self.policy.actor))
            conditions.extend([
                V5Document.confidential.is_(False)
                | self.policy.can_read_confidential(),
                exists(
                    select(DocumentKBLink.kb_id).where(
                        DocumentKBLink.document_id == V5Document.document_id,
                        DocumentKBLink.state == "active",
                        DocumentKBLink.kb_id.in_(manageable_kb_ids),
                    )
                ),
                ~exists(
                    select(DocumentKBLink.kb_id).where(
                        DocumentKBLink.document_id == V5Document.document_id,
                        DocumentKBLink.state == "active",
                        ~DocumentKBLink.kb_id.in_(manageable_kb_ids),
                    )
                ),
            ])
        total = int(await self.db.scalar(
            select(func.count(V5Document.document_id)).where(*conditions)
        ) or 0)
        rows = (await self.db.execute(
            select(
                V5Document.document_id,
                V5Document.name,
                _DISPLAY_TITLE,
                V5Document.extension,
                V5Document.size_bytes,
                V5Document.confidential,
                V5Document.latest_source_revision,
                V5Document.updated_at,
            )
            .where(*conditions)
            .order_by(V5Document.updated_at.desc(), V5Document.document_id)
            .limit(limit)
            .offset(offset)
        )).mappings().all()
        return {
            "items": [
                {
                    "document_id": row["document_id"],
                    "name": row["name"],
                    "display_title": row.get("display_title") or row["name"],
                    "extension": row["extension"],
                    "size_bytes": row["size_bytes"],
                    "confidential": bool(row["confidential"]),
                    "latest_source_revision": row["latest_source_revision"],
                    "updated_at": row["updated_at"],
                }
                for row in rows
            ],
            "total": total,
        }

    async def can_manage_all_active_kbs(self, document_id: UUID) -> bool:
        """Check whether the current actor may publish a document across all its active KBs.

        Per the multi-KB atomic publication contract (§4.4), ADMIN may only publish
        when they manage EVERY active KB linked to the document (and satisfy
        confidentiality). No unauthorized KB names or IDs are ever exposed.
        """
        if await self.is_super_admin():
            return True
        doc = await self._document(document_id)
        if doc is None:
            return False
        if doc["confidential"] and not await self.can_manage_document_confidentiality():
            return False
        manageable_kb_ids = select(KnowledgeBase.kb_id).where(
            self.policy.library("add"),
            ~KnowledgeBase.settings.has_key("internal_kind"),
        )
        active_links = (
            DocumentKBLink.document_id == document_id,
            DocumentKBLink.state == "active",
        )
        total_links = int(await self.db.scalar(
            select(func.count()).select_from(DocumentKBLink).where(*active_links)
        ) or 0)
        if total_links == 0:
            return False
        manageable_links = int(await self.db.scalar(
            select(func.count())
            .select_from(DocumentKBLink)
            .where(*active_links, DocumentKBLink.kb_id.in_(manageable_kb_ids))
        ) or 0)
        return manageable_links == total_links

    async def first_manageable_kb_id(self, document_id: UUID) -> UUID | None:
        """Return one active manageable KB ID for ADMIN navigation, or None."""
        manageable_kb_ids = select(KnowledgeBase.kb_id).where(
            self.policy.library("add"),
            ~KnowledgeBase.settings.has_key("internal_kind"),
        )
        return await self.db.scalar(
            select(DocumentKBLink.kb_id)
            .where(
                DocumentKBLink.document_id == document_id,
                DocumentKBLink.state == "active",
                DocumentKBLink.kb_id.in_(manageable_kb_ids),
            )
            .order_by(DocumentKBLink.created_at.asc(), DocumentKBLink.kb_id.asc())
            .limit(1)
        )

    async def upload_options(self) -> dict[str, Any]:
        statement = (
            select(
                KnowledgeBase.kb_id,
                KnowledgeBase.name,
                KnowledgeBase.visibility,
                KnowledgeBase.confidential,
            )
            .where(
                self.policy.library("add"),
                ~KnowledgeBase.settings.has_key("internal_kind"),
            )
            .order_by(KnowledgeBase.name, KnowledgeBase.kb_id)
        )
        rows = (await self.db.execute(statement)).mappings().all()
        can_confidential = bool(
            rows and await self.can_manage_document_confidentiality()
        )
        return {
            "processing_defaults": await flow.public_defaults(self.db),
            "knowledge_bases": [dict(row) for row in rows],
            "can_confidential": can_confidential,
            "maximum_open_stage": get_max_open_stage().value,
            "stages": [
                "UPLOAD", "MARKDOWN", "VLM_CAPTION", "CHUNK",
                "EMBEDDING", "MILVUS", "PUBLISHED",
            ],
        }
