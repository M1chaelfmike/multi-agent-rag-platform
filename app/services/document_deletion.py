"""Resumable document deletion across PostgreSQL, local objects and Milvus rows."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import json
import os
import re
from uuid import UUID, uuid4

from anyio import to_thread
from sqlalchemy import select, text

from app.schemas.document_management import DeleteAccepted, DeleteStatus
from app.services.document_management import DocumentNotFound
from app.services.document_storage import DocumentBlobStore, DocumentStorageUnavailable
from app.services.index_versions import IndexVersionService
from app.services.index_version_contract import StaleCurrentVersion
from app.services.milvus_filter import DENSE_DATABASE


_MILVUS_KEY = re.compile(
    rf"cdp-dense/1/({DENSE_DATABASE.pattern})/"
    r"g[1-9][0-9]*/(d1_[0-9a-f]{64})"
)


class ExternalCleanupError(RuntimeError):
    pass


@dataclass(frozen=True)
class MilvusCleanupProof:
    document_rows: int
    total_rows: int
    collection_dropped: bool


class MilvusDocumentPurger:
    """Delete exact document metadata rows. Never drop a non-empty collection."""

    def __init__(self, uri: str | None = None, token: str = ""):
        self._explicit_uri = uri is not None
        self.uri = uri if uri is not None else os.getenv("CDP_MILVUS_URI", "")
        self.token = token or os.getenv("CDP_MILVUS_TOKEN", "")

    def purge(self, object_key: str, document_id: UUID, *, may_drop: bool) -> MilvusCleanupProof:
        match = _MILVUS_KEY.fullmatch(object_key)
        if not match:
            raise ExternalCleanupError("unrecognized Milvus object key")
        from app.db.bootstrap_runtime import bootstrap_store
        from app.services.infrastructure_clients import active_infrastructure
        from pymilvus import MilvusClient

        database, collection = match.groups()
        literal = f'doc_id == "{document_id}"'
        current = active_infrastructure.get()
        if not self._explicit_uri and current is not None and "milvus" in current.services:
            cfg = current.services["milvus"][0].settings
            if (cfg.database or "").strip() != database:
                raise ExternalCleanupError("Milvus database mismatch")
            client = current.milvus()
        elif not self._explicit_uri and bootstrap_store().managed:
            raise ExternalCleanupError("INFRASTRUCTURE_MILVUS_CONTEXT_REQUIRED")
        else:
            if not self.uri:
                raise ExternalCleanupError("Milvus connection is not configured")
            client = MilvusClient(
                uri=self.uri, db_name=database, token=self.token,
                dedicated=True, timeout=45,
            )
        try:
            if not client.has_collection(collection, timeout=45):
                # Absence is a valid verified terminal state after a retry.
                return MilvusCleanupProof(0, 0, True)
            before = int(client.query(
                collection, filter=literal, output_fields=["count(*)"],
                consistency_level="Strong", timeout=45,
            )[0]["count(*)"])
            if before:
                client.delete(collection, filter=literal, timeout=45)
                client.flush(collection, timeout=45)
            document_rows = int(client.query(
                collection, filter=literal, output_fields=["count(*)"],
                consistency_level="Strong", timeout=45,
            )[0]["count(*)"])
            total_rows = int(client.query(
                collection, filter="", output_fields=["count(*)"],
                consistency_level="Strong", timeout=45,
            )[0]["count(*)"])
            if document_rows != 0:
                raise ExternalCleanupError("document vector rows remain after delete")
            dropped = False
            if total_rows == 0 and may_drop:
                client.drop_collection(collection, timeout=45)
                dropped = not client.has_collection(collection, timeout=45)
                if not dropped:
                    raise ExternalCleanupError("empty collection could not be dropped")
            return MilvusCleanupProof(0, total_rows, dropped)
        finally:
            client.close()


class DocumentDeletionService:
    def __init__(self, api, blobs: DocumentBlobStore, index_versions: IndexVersionService,
                 milvus: MilvusDocumentPurger | None = None):
        self.api = api
        self.db = api.db
        self.blobs = blobs
        self.index_versions = index_versions
        self.milvus = milvus or MilvusDocumentPurger()

    async def _authorized(self, document_id: UUID, *, lock: bool) -> dict:
        if not await self.db.scalar(select(self.api.policy.is_super_admin())):
            raise DocumentNotFound(document_id)
        suffix = " FOR UPDATE" if lock else ""
        doc = (await self.db.execute(text(
            "SELECT * FROM v5_documents WHERE document_id=:document AND state='active'" + suffix
        ), {"document": document_id})).mappings().one_or_none()
        if doc is None:
            raise DocumentNotFound(document_id)
        return doc

    async def start(self, document_id: UUID) -> DeleteAccepted:
        async with self.api.transaction():
            await self.db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {
                "key": f"document-delete:{document_id}",
            })
            existing = (await self.db.execute(text("""
                SELECT * FROM v5_document_deletions
                 WHERE document_id=:document FOR UPDATE
            """), {"document": document_id})).mappings().one_or_none()
            if existing is not None and existing["actor_id"] == self.api.owner:
                return DeleteAccepted(
                    job_id=existing["job_id"], document_id=document_id,
                    state=existing["state"],
                )
            doc = await self._authorized(document_id, lock=True)
            job_id = uuid4()
            await self.db.execute(text("""
                INSERT INTO v5_document_deletions(
                    job_id,document_id,actor_id,state,attempt,plan,created_at,updated_at
                ) VALUES(
                    :job,:document,:actor,'hiding',0,'{}'::jsonb,
                    clock_timestamp(),clock_timestamp()
                )
            """), {
                "job": job_id, "document": document_id, "actor": self.api.owner,
            })
            await self.db.execute(text("""
                UPDATE v5_documents
                   SET state='deleting',updated_at=clock_timestamp(),rev=rev+1
                 WHERE document_id=:document
            """), {"document": document_id})
            await self._plan(job_id, doc)
            # Audit rows survive the full metadata purge. The legacy doc_id
            # column has a RESTRICT FK to kb_documents, so retain both stable
            # identifiers in the unconstrained details object instead.
            await self.db.execute(text("""
                INSERT INTO identity_audit_events(
                    event_id,actor_id,action,outcome,details
                ) VALUES(
                    :event,:actor,'document.delete.request','allow',
                    CAST(:details AS jsonb)
                )
            """), {
                "event": uuid4(),
                "actor": self.api.owner,
                "details": json.dumps({
                    "document_id": str(document_id),
                    "processing_doc_id": str(doc["processing_doc_id"]),
                }, separators=(",", ":")),
            })
            return DeleteAccepted(job_id=job_id, document_id=document_id, state="hiding")

    async def _plan(self, job_id: UUID, doc) -> None:
        processing_doc = doc["processing_doc_id"]
        resources = (await self.db.execute(text("""
            WITH candidates(object_id) AS (
                SELECT c.object_id
                  FROM v5_document_source_versions s
                  JOIN contents c USING(content_id)
                 WHERE s.document_id=:document
                UNION
                SELECT a.object_id FROM v5_artifacts a
                 WHERE a.doc_id=:processing
                UNION
                SELECT r.stored_object_id FROM v5_index_version_resources r
                 WHERE r.doc_id=:processing
                UNION
                SELECT i.dense_id FROM v5_index_versions i WHERE i.doc_id=:processing
                UNION
                SELECT i.lexical_ref FROM v5_index_versions i
                 WHERE i.doc_id=:processing AND i.lexical_ref IS NOT NULL
            )
            SELECT o.* FROM candidates c JOIN stored_objects o USING(object_id)
            ORDER BY o.object_id
        """), {
            "document": doc["document_id"], "processing": processing_doc,
        })).mappings().all()
        for obj in resources:
            shared = await self._is_shared(obj["object_id"], processing_doc)
            await self.db.execute(text("""
                INSERT INTO v5_document_deletion_resources(
                    job_id,stored_object_id,backend,object_key,object_version,
                    checksum,shared,state,proof
                ) VALUES(
                    :job,:object,:backend,:key,:version,:checksum,:shared,'pending','{}'::jsonb
                ) ON CONFLICT(job_id,stored_object_id) DO NOTHING
            """), {
                "job": job_id, "object": obj["object_id"],
                "backend": obj["backend"], "key": obj["object_key"],
                "version": obj["object_version"], "checksum": obj["checksum"],
                "shared": shared,
            })
        versions = (await self.db.execute(text("""
            SELECT r.index_version_id,r.stored_object_id
              FROM v5_index_version_resources r
             WHERE r.doc_id=:processing
        """), {"processing": processing_doc})).mappings().all()
        for row in versions:
            await self.db.execute(text("""
                INSERT INTO v5_document_deletion_versions(
                    job_id,index_version_id,stored_object_id,state
                ) VALUES(:job,:version,:object,'pending')
                ON CONFLICT DO NOTHING
            """), {
                "job": job_id, "version": row["index_version_id"],
                "object": row["stored_object_id"],
            })
        await self.db.execute(text("""
            UPDATE v5_document_deletions
               SET plan=plan || jsonb_build_object(
                   'resources',CAST(:count AS integer),'planned',true
               )
             WHERE job_id=:job
        """), {
            "job": job_id, "count": len(resources),
        })

    async def _is_shared(self, object_id: UUID, processing_doc: UUID) -> bool:
        return bool(await self.db.scalar(text("""
            SELECT
              EXISTS(
                SELECT 1 FROM contents c
                 WHERE c.object_id=:object
                   AND (
                     EXISTS(SELECT 1 FROM assets a WHERE a.content_id=c.content_id)
                     OR EXISTS(
                       SELECT 1 FROM v5_document_source_versions s
                        WHERE s.content_id=c.content_id AND s.document_id<>(
                          SELECT document_id FROM v5_documents
                           WHERE processing_doc_id=:doc
                        )
                     )
                     OR EXISTS(
                       SELECT 1 FROM kb_documents d
                        WHERE d.content_id=c.content_id
                          AND d.kb_document_id<>:doc AND d.state<>'retired'
                     )
                   )
              )
              OR EXISTS(
                SELECT 1 FROM v5_artifacts a
                 WHERE a.object_id=:object AND a.doc_id<>:doc
              )
              OR EXISTS(
                SELECT 1 FROM v5_index_version_resources r
                 WHERE r.stored_object_id=:object AND r.doc_id<>:doc
              )
              OR EXISTS(
                SELECT 1 FROM pins p
                 WHERE p.object_id=:object AND p.generation=(
                   SELECT generation FROM stored_objects WHERE object_id=:object
                 ) AND p.released_at IS NULL
                   AND p.doc_id IS DISTINCT FROM :doc
                   AND NOT EXISTS(
                     SELECT 1 FROM v5_runs r
                      WHERE r.run_id=p.run_id AND r.doc_id=:doc
                   )
                   AND NOT EXISTS(
                     SELECT 1 FROM v5_artifacts a
                      WHERE a.artifact_id=p.artifact_id AND a.doc_id=:doc
                   )
                   AND NOT EXISTS(
                     SELECT 1 FROM v5_versions v
                      WHERE v.version_id=p.version_id AND v.doc_id=:doc
                   )
              )
              OR EXISTS(
                SELECT 1 FROM cleanups x
                 WHERE x.object_id=:object
                   AND x.phase IN ('grace','deleting','retry')
              )
        """), {"object": object_id, "doc": processing_doc}))

    async def _repoint(self, job_id: UUID, doc) -> None:
        """Advance every affected KB snapshot before any physical object is removed."""
        resource_scopes = (await self.db.execute(text("""
            SELECT DISTINCT iv.scope_id,iv.kb_id,iv.vector_space_id
              FROM v5_index_current_versions c
              JOIN v5_dense_index_versions iv ON iv.index_version_id=c.index_version_id
              JOIN v5_index_version_resources r ON r.index_version_id=iv.index_version_id
             WHERE r.doc_id=:doc
        """), {"doc": doc["processing_doc_id"]})).mappings().all()
        for scope in resource_scopes:
            done = False
            for retry in range(3):
                async with self.api.db.begin_nested():
                    # Read in the API transaction, while IndexVersionService
                    # performs its own short, serialized transactions below.
                    current = (await self.db.execute(text("""
                        SELECT c.index_version_id,c.generation,
                               iv.model_identity,iv.vector_space
                          FROM v5_index_current_versions c
                          JOIN v5_dense_index_versions iv USING(index_version_id)
                         WHERE c.scope_id=:scope
                    """), {"scope": scope["scope_id"]})).mappings().one()
                    resources = (await self.db.execute(text("""
                        SELECT stored_object_id,doc_id FROM v5_index_version_resources
                         WHERE index_version_id=:version ORDER BY stored_object_id
                    """), {"version": current["index_version_id"]})).mappings().all()
                    retained = [
                        item["stored_object_id"] for item in resources
                        if item["doc_id"] != doc["processing_doc_id"]
                    ]
                    if not retained:
                        done = True
                        break
                    # This nested transaction must release before the independent
                    # IndexVersion transactions can lock the same current row.
                if done:
                    break
                try:
                    from app.services.index_version_contract import VectorSpaceIdentity
                    vector = VectorSpaceIdentity.from_persisted(
                        current["model_identity"], current["vector_space"],
                    )
                    created = await self.index_versions.create(
                        kb_id=scope["kb_id"], vector_space=vector,
                        request_key=f"s78-remove:{job_id}:{scope['scope_id']}:{retry}",
                    )
                    async with self.api.db.begin_nested():
                        resources = (await self.db.execute(text("""
                            SELECT stored_object_id,doc_id FROM v5_index_version_resources
                             WHERE index_version_id=:version ORDER BY stored_object_id
                        """), {"version": current["index_version_id"]})).mappings().all()
                        retained = [
                            item["stored_object_id"] for item in resources
                            if item["doc_id"] != doc["processing_doc_id"]
                        ]
                    await self.index_versions.bind(created.index_version_id, retained)
                    await self.index_versions.validate(created.index_version_id)
                    await self.index_versions.switch(
                        created.index_version_id,
                        expected_current_version_id=current["index_version_id"],
                        expected_generation=current["generation"],
                    )
                    done = True
                    break
                except StaleCurrentVersion:
                    continue
            if not done:
                raise ExternalCleanupError("current IndexVersion could not be advanced")

    async def _external(self, job_id: UUID, doc) -> None:
        from app.db.bootstrap_runtime import bootstrap_store
        from app.services.infrastructure_clients import active_infrastructure
        from app.services.infrastructure_configuration import operation

        rows = (await self.db.execute(text("""
            SELECT * FROM v5_document_deletion_resources
             WHERE job_id=:job AND state='pending' ORDER BY stored_object_id
        """), {"job": job_id})).mappings().all()
        managed = bootstrap_store().managed
        for row in rows:
            backend = row["backend"]
            shared = await self._is_shared(
                row["stored_object_id"], doc["processing_doc_id"],
            )
            proof: dict
            if backend == "milvus":
                call = partial(
                    self.milvus.purge,
                    row["object_key"],
                    doc["processing_doc_id"],
                    may_drop=not shared,
                )
                if managed and not getattr(self.milvus, "_explicit_uri", False) and active_infrastructure.get() is None:
                    async with operation(("milvus",)):
                        result = await to_thread.run_sync(call)
                else:
                    result = await to_thread.run_sync(call)
                proof = {
                    "document_rows": result.document_rows,
                    "total_rows": result.total_rows,
                    "collection_dropped": result.collection_dropped,
                }
            elif backend in ("local", "minio"):
                async def _clean_blob():
                    if shared:
                        return {
                            "kept": "shared_reference",
                            "already_absent": await to_thread.run_sync(
                                self.blobs.absent, backend, row["object_key"],
                            ),
                        }
                    await to_thread.run_sync(
                        self.blobs.remove, backend, row["object_key"],
                    )
                    if not await to_thread.run_sync(
                        self.blobs.absent, backend, row["object_key"],
                    ):
                        raise ExternalCleanupError("external object still exists")
                    return {"deleted": True}

                if backend == "minio" and managed and getattr(self.blobs, "managed", False) and active_infrastructure.get() is None:
                    async with operation(("minio",)):
                        proof = await _clean_blob()
                else:
                    proof = await _clean_blob()
            elif backend in ("pg",):
                proof = {"deleted": True}
            else:
                raise ExternalCleanupError(f"unsupported external backend: {backend}")
            state = "shared" if shared else "verified"
            await self.db.execute(text("""
                UPDATE v5_document_deletion_resources
                   SET state=:state,proof=CAST(:proof AS jsonb),verified_at=clock_timestamp()
                 WHERE job_id=:job AND stored_object_id=:object
            """), {
                "state": state, "proof": json.dumps(proof), "job": job_id,
                "object": row["stored_object_id"],
            })
            if not shared:
                await self.db.execute(text("""
                    UPDATE stored_objects SET state='gone',rev=rev+1
                     WHERE object_id=:object
                """), {"object": row["stored_object_id"]})

    async def progress(self, job_id: UUID) -> DeleteStatus:
        job = (await self.db.execute(text("""
            SELECT * FROM v5_document_deletions WHERE job_id=:job
        """), {"job": job_id})).mappings().one_or_none()
        if job is None:
            raise DocumentNotFound(job_id)
        if job["state"] == "verified":
            await self.db.rollback()
            return await self.status(job_id)
        doc = (await self.db.execute(text("""
            SELECT * FROM v5_documents WHERE document_id=:document
        """), {"document": job["document_id"]})).mappings().one_or_none()
        if doc is None:
            raise DocumentNotFound(job["document_id"])
        try:
            await self._plan(job_id, doc)
            plan = job["plan"] if isinstance(job["plan"], dict) else {}
            if job["state"] in ("hiding", "repointing") or (
                job["state"] == "failed" and not plan.get("repointed")
            ):
                await self.db.execute(text("""
                    UPDATE v5_document_deletions SET state='repointing',
                        attempt=attempt+1,updated_at=clock_timestamp()
                     WHERE job_id=:job
                """), {"job": job_id})
                await self._repoint(job_id, doc)
                await self.db.execute(text("""
                    UPDATE v5_document_deletions SET state='external',
                        plan=plan || jsonb_build_object('repointed',true),
                        updated_at=clock_timestamp(),last_error=NULL WHERE job_id=:job
                """), {"job": job_id})
                await self.db.commit()
                job = dict(job, state="external")
            if job["state"] in ("external", "failed"):
                await self.db.execute(text("""
                    UPDATE v5_document_deletions SET state='external',
                        attempt=attempt+1,updated_at=clock_timestamp(),last_error=NULL
                     WHERE job_id=:job
                """), {"job": job_id})
                await self._external(job_id, doc)
                await self.db.execute(text("""
                    UPDATE v5_document_deletions SET state='metadata',
                        updated_at=clock_timestamp() WHERE job_id=:job
                """), {"job": job_id})
                await self.db.commit()
                job = dict(job, state="metadata")
            if job["state"] == "metadata":
                await self.db.execute(text("SELECT s78_purge_document(:job)"), {
                    "job": job_id,
                })
                await self.db.commit()
        except Exception as exc:
            await self.db.rollback()
            await self.db.execute(text("""
                UPDATE v5_document_deletions
                   SET state='failed',last_error=:error,updated_at=clock_timestamp()
                 WHERE job_id=:job
            """), {"job": job_id, "error": f"{type(exc).__name__}: {exc}"})
            await self.db.commit()
        return await self.status(job_id)

    async def status(self, job_id: UUID) -> DeleteStatus:
        async with self.api.transaction():
            if not await self.db.scalar(select(self.api.policy.is_super_admin())):
                raise DocumentNotFound(job_id)
            job = (await self.db.execute(text("""
                SELECT * FROM v5_document_deletions WHERE job_id=:job
            """), {"job": job_id})).mappings().one_or_none()
            if job is None:
                raise DocumentNotFound(job_id)
            resources = (await self.db.execute(text("""
                SELECT stored_object_id,backend,object_key,shared,state,proof,verified_at
                  FROM v5_document_deletion_resources
                 WHERE job_id=:job ORDER BY stored_object_id
            """), {"job": job_id})).mappings().all()
            return DeleteStatus(
                job_id=job_id, document_id=job["document_id"],
                state=job["state"], attempt=job["attempt"],
                last_error=job["last_error"], plan=job["plan"] or {},
                resources=[
                    {
                        "stored_object_id": str(row["stored_object_id"]),
                        "backend": row["backend"], "object_key": row["object_key"],
                        "shared": row["shared"], "state": row["state"],
                        "proof": row["proof"], "verified_at": row["verified_at"],
                    }
                    for row in resources
                ],
            )
