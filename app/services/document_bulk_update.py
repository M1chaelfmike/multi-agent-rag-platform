"""Idempotent document update scan and durable job dispatch."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from uuid import UUID, uuid4

from sqlalchemy import text

from app.schemas.document_management import BulkUpdateItem, BulkUpdateResponse
from app.services.chunking import configuration as chunking
from app.services.document_management import DocumentNotFound, DocumentService


def _dispatch_key(source_version_id: UUID, missing: list[dict]) -> str:
    encoded = json.dumps(
        [str(source_version_id), missing],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()
    return "s78-update:" + sha256(encoded).hexdigest()


class DocumentUpdateScanner:
    """Scans real matrix identities and dispatches only missing combinations."""

    def __init__(self, document_service: DocumentService):
        self.documents = document_service
        self.api = document_service.api
        self.db = document_service.db

    async def _can_process(self, doc) -> bool:
        return (
            doc["owner_id"] == self.api.owner
            or await self.documents._has_doc_grant(
                doc["processing_doc_id"], "process", allow_owner=False,
            )
        )

    async def _queue_document(self, doc, *, kind: str) -> BulkUpdateItem:
        from app.services.document_stages import DocumentStage, require_open_stage

        require_open_stage(DocumentStage.PUBLISHED)
        matrix = await self.documents._matrix(doc)
        missing = [
            {
                "chunker_id": cell.chunker_id,
                "chunker_revision": cell.chunker_revision,
                "embedding_identity": cell.embedding_identity,
            }
            for cell in matrix.cells
            if cell.status != "processed"
        ]
        if not missing:
            return BulkUpdateItem(
                document_id=doc["document_id"], update_job_id=None,
                missing=[], state="up_to_date",
            )
        _, settings = await chunking.load(self.db)
        requested = {item["chunker_id"]: item["chunker_revision"] for item in missing}
        snapshot = chunking.accept(settings, [
            chunking.Selection(strategy_id=sid, strategy_revision=rev)
            for sid, rev in requested.items()
        ])
        from app.services.structure_bundle import accepted_rules
        rules = await accepted_rules(self.db, doc["extension"])
        embeddings = [asdict(item) for item in await self.documents._embedding_configs()]
        caption_id = await self.db.scalar(text(
            "SELECT vlm_caption_model_id FROM system_default_models WHERE singleton"
        ))
        binding = {"vlm_model_id": str(caption_id)} if caption_id else {}
        dispatch = _dispatch_key(doc["current_source_version_id"], [*missing, snapshot, rules, binding])
        existing = (await self.db.execute(text("""
            SELECT j.* FROM v5_document_update_jobs j
             WHERE j.document_id=:document
               AND j.run_kind<>'document_ai'
               AND (j.state IN ('queued','running') OR j.dispatch_key=:dispatch)
             ORDER BY (j.state IN ('queued','running')) DESC,j.created_at DESC
             LIMIT 1
             FOR UPDATE
        """), {
            "document": doc["document_id"], "dispatch": dispatch,
        })).mappings().one_or_none()
        if existing is not None:
            if existing["state"] in ("queued", "running"):
                return BulkUpdateItem(
                    document_id=doc["document_id"],
                    update_job_id=existing["job_id"],
                    missing=missing, state="already_queued",
                )
            if existing["state"] == "succeeded":
                # The matrix may have become stale because a configuration
                # changed after this source finished. A failed attempt is
                # retried in place; a successful one needs a new dispatch.
                if existing["dispatch_key"] == dispatch:
                    return BulkUpdateItem(
                        document_id=doc["document_id"],
                        update_job_id=existing["job_id"],
                        missing=missing, state="up_to_date",
                    )
            if existing["state"] == "failed":
                await self.db.execute(text("""
                    UPDATE v5_document_update_jobs
                       SET state='queued',last_error=NULL,started_at=NULL,
                           finished_at=NULL,missing=CAST(:missing AS jsonb)
                     WHERE job_id=:job
                """), {
                    "job": existing["job_id"],
                    "missing": json.dumps(missing, ensure_ascii=False),
                })
                return BulkUpdateItem(
                    document_id=doc["document_id"],
                    update_job_id=existing["job_id"],
                    missing=missing, state="queued",
                )
        entry_id, job_id = uuid4(), uuid4()
        await self.documents._entry(
            entry_id, doc["document_id"], doc["current_source_version_id"],
            kind, f"{kind}:{dispatch}", {"missing_count": len(missing), "chunk_snapshot": snapshot,
                                        "document_rules": rules, "embedding_snapshot": embeddings, **binding},
        )
        await self.db.execute(text("""
            INSERT INTO v5_document_update_jobs(
                job_id,document_id,entry_id,source_version_id,dispatch_key,
                missing,state,requested_by,created_at
            ) VALUES(
                :job,:document,:entry,:source,:dispatch,CAST(:missing AS jsonb),
                'queued',:actor,clock_timestamp()
            )
        """), {
            "job": job_id, "document": doc["document_id"], "entry": entry_id,
            "source": doc["current_source_version_id"], "dispatch": dispatch,
            "missing": json.dumps(missing, ensure_ascii=False),
            "actor": self.api.owner,
        })
        return BulkUpdateItem(
            document_id=doc["document_id"], update_job_id=job_id,
            missing=missing, state="queued",
        )

    async def queue_in_transaction(self, doc, *, kind: str) -> BulkUpdateItem:
        """Enqueue from a caller-owned transaction after a new source version."""
        return await self._queue_document(doc, kind=kind)

    async def bulk_update(self, *, limit: int = 10000) -> BulkUpdateResponse:
        async with self.api.transaction():
            rows = (await self.db.execute(text("""
                SELECT * FROM v5_documents
                 WHERE state='active'
                 ORDER BY updated_at,document_id
                 LIMIT :limit
            """), {"limit": limit})).mappings().all()
            items: list[BulkUpdateItem] = []
            for doc in rows:
                if not await self._can_process(doc):
                    continue
                try:
                    items.append(await self._queue_document(doc, kind="bulk_update"))
                except Exception as exc:
                    items.append(BulkUpdateItem(
                        document_id=doc["document_id"], update_job_id=None,
                        missing=[], state="failed",
                        error=f"{type(exc).__name__}: {exc}",
                    ))
            return BulkUpdateResponse(
                scanned=len(rows),
                queued=sum(item.state == "queued" for item in items),
                up_to_date=sum(item.state in ("up_to_date", "already_queued") for item in items),
                items=items,
            )

    async def retry(self, document_id: UUID) -> BulkUpdateItem:
        async with self.api.transaction():
            doc = (await self.db.execute(text("""
                SELECT * FROM v5_documents
                 WHERE document_id=:document AND state='active'
                 FOR UPDATE
            """), {"document": document_id})).mappings().one_or_none()
            if doc is None or not await self._can_process(doc):
                raise DocumentNotFound(document_id)
            return await self._queue_document(doc, kind="retry")
