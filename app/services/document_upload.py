"""Upload-only V5 document lifecycle. No downstream processing is scheduled."""
from __future__ import annotations

import json
from uuid import UUID, uuid4

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError

from app.models.knowledge import KnowledgeBase
from app.services.document_access import DocumentAccessService
from app.services.processing_defaults import defaults
from app.services.document_stages import (
    DocumentStage,
    complete_vector_target, get_max_open_stage,
    require_open_stage,
)
from app.services.document_storage import (
    DocumentBlobStore,
    DocumentStorageUnavailable,
    StagedSource,
)


DOMAIN = "cdp-document-originals-v1"


class UploadPermissionDenied(RuntimeError):
    pass


class UploadConflict(RuntimeError):
    pass


class OriginalStorageUnavailable(DocumentStorageUnavailable):
    pass


async def lock_and_check_unique_sha256(
    db,
    digest: bytes,
    *,
    current_source_version_id: UUID | None = None,
    conflict_cls: type[Exception] = UploadConflict,
) -> None:
    """Serialize writes for a raw-content SHA256 and reject global duplicates.

    Includes all documents and historical/logically-deleted source versions
    without leaking cross-KB or cross-document identity.
    """
    await db.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
        {"key": f"document-content:{digest.hex()}"},
    )
    if current_source_version_id is not None:
        same_current = (await db.execute(text("""
            SELECT 1 FROM v5_document_source_versions
             WHERE source_version_id=:source AND sha256=:sha
             LIMIT 1
        """), {"source": current_source_version_id, "sha": digest})).scalar_one_or_none()
        if same_current is not None:
            raise conflict_cls("DOCUMENT_CONTENT_SAME_AS_CURRENT")
    exists = (await db.execute(text("""
        SELECT 1 FROM v5_document_source_versions WHERE sha256=:sha
        UNION ALL
        SELECT 1 FROM v5_documents WHERE sha256=:sha
        LIMIT 1
    """), {"sha": digest})).scalar_one_or_none()
    if exists is not None:
        raise conflict_cls("DOCUMENT_CONTENT_DUPLICATE")


class UploadOnlyDocumentService:
    """Create or replace immutable originals and stop at UPLOAD."""

    def __init__(self, api, blobs: DocumentBlobStore):
        self.api = api
        self.db = api.db
        self.blobs = blobs
        self.access = DocumentAccessService(api)

    async def _resolve_options(self, target, images):
        policy = await defaults(self.db) if target is None or images is None else None
        if target is None:
            target = DocumentStage(policy.target_stage) if policy else get_max_open_stage()
        if images is None:
            images = policy.analyze_images if policy else True
        return await self._validate_stage(target), images

    async def _validate_stage(self, target_stage: DocumentStage) -> DocumentStage:
        return complete_vector_target(require_open_stage(target_stage))

    async def _start_processing(
        self,
        document_id: UUID,
        source_version_id: UUID,
        target_stage: DocumentStage,
        analyze_images: bool | None = None,
        *,
        upload_kbs: tuple[UUID, ...] | None = None,
    ) -> dict | None:
        if target_stage == DocumentStage.UPLOAD:
            return None
        from app.services.task_center import (
            TaskAccessDenied,
            TaskCenterService,
            TaskConflict,
            TaskValidationError,
        )

        # Only a newly accepted upload or replacement opts in. Existing queued
        # jobs, explicit reprocessing and Markdown-only pauses stay untouched.
        options = {}
        if upload_kbs is not None and target_stage != DocumentStage.MARKDOWN:
            options["extra_details"] = {
                "auto_document_ai": True,
                "document_ai_kb_id": str(upload_kbs[0]) if len(upload_kbs) == 1 else None,
            }
        try:
            result = await TaskCenterService(self.api).start_run(
                document_id=document_id,
                source_version_id=source_version_id,
                target_stage=target_stage.value,
                **({"analyze_images": analyze_images} if analyze_images is not None else {}),
                start_stage=DocumentStage.MARKDOWN,
                run_kind="start",
                force_rebuild=False,
                **options,
            )
        except TaskAccessDenied as exc:
            raise UploadPermissionDenied(str(exc)) from exc
        except (TaskConflict, TaskValidationError) as exc:
            raise UploadConflict(str(exc)) from exc
        return result["run"]

    async def _validate_kbs(self, kb_ids: list[UUID]) -> tuple[UUID, ...]:
        targets = tuple(sorted(set(kb_ids), key=str))
        if not targets:
            raise UploadPermissionDenied("at least one target KB is required")
        allowed = set((await self.db.execute(
            select(KnowledgeBase.kb_id).where(
                KnowledgeBase.kb_id.in_(targets),
                self.api.policy.library("add"),
            )
        )).scalars().all())
        if allowed != set(targets):
            raise UploadPermissionDenied("one or more target KBs are not manageable")
        return targets

    async def _validate_confidentiality(self, confidential: bool) -> None:
        if confidential and not await self.access.can_manage_document_confidentiality():
            raise UploadPermissionDenied(
                "current account lacks global confidentiality qualification"
            )

    async def _anchor(self, content_id: UUID, filename: str) -> UUID:
        owner = self.api.owner
        await self.db.execute(text(
            "SELECT pg_advisory_xact_lock(hashtext(:key))"
        ), {"key": f"document-anchor:{owner}"})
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
                "kb": anchor,
                "owner": owner,
                "settings": json.dumps({
                    "internal_kind": "document_processing_anchor",
                }, separators=(",", ":")),
            })
        processing_doc = uuid4()
        await self.db.execute(text("""
            INSERT INTO kb_documents(
                kb_document_id,kb_id,content_id,creator_id,name,confidential,state,
                overrides,metadata,metadata_rev,policy_epoch,publish_generation,rev
            ) VALUES(
                :doc,:kb,:content,:owner,:name,true,'active',NULL,'{}'::jsonb,
                0,0,0,0
            )
        """), {
            "doc": processing_doc,
            "kb": anchor,
            "content": content_id,
            "owner": owner,
            "name": filename,
        })
        return processing_doc

    async def _register_content(
        self,
        staged: StagedSource,
        *,
        current_source_version_id: UUID | None = None,
    ) -> tuple[UUID, tuple[UUID, int] | None]:
        if self.blobs.backend != "minio":
            raise OriginalStorageUnavailable(
                "official document uploads require MinIO original storage"
            )
        await lock_and_check_unique_sha256(
            self.db,
            staged.sha256,
            current_source_version_id=current_source_version_id,
        )
        existing = (await self.db.execute(text("""
            SELECT content_id FROM contents
             WHERE domain=:domain AND sha256=:sha AND state='verified'
             LIMIT 1
        """), {"domain": DOMAIN, "sha": staged.sha256})).scalar_one_or_none()
        if existing is not None:
            self.blobs.discard_staged(staged)
            return existing, None
        object_id, content_id = uuid4(), uuid4()
        generation = await self.db.scalar(text(
            "SELECT nextval('storage_generation')"
        ))
        key = await self.blobs.publish_async(staged, object_id, generation)
        try:
            await self.db.execute(text("""
                INSERT INTO stored_objects(
                    object_id,generation,backend,object_key,object_version,
                    checksum,size,state,attempt_id,rev
                ) VALUES(
                    :object,:generation,:backend,:key,:version,:sha,:size,
                    'live',NULL,0
                )
            """), {
                "object": object_id,
                "generation": generation,
                "backend": self.blobs.backend,
                "key": key,
                "version": str(generation),
                "sha": staged.sha256,
                "size": staged.size_bytes,
            })
            await self.db.execute(text("""
                INSERT INTO contents(
                    content_id,domain,sha256,size,object_id,generation,state,rev
                ) VALUES(
                    :content,:domain,:sha,:size,:object,:generation,'verified',0
                )
            """), {
                "content": content_id,
                "domain": DOMAIN,
                "sha": staged.sha256,
                "size": staged.size_bytes,
                "object": object_id,
                "generation": generation,
            })
        except Exception as exc:
            try:
                self.blobs.remove(self.blobs.backend, key)
            except Exception as cleanup:
                raise OriginalStorageUnavailable(
                    "database registration failed and MinIO compensation failed "
                    f"for object {object_id.hex}.{generation}"
                ) from cleanup
            if isinstance(exc, IntegrityError):
                raise UploadConflict("DOCUMENT_CONTENT_DUPLICATE") from None
            raise
        return content_id, (object_id, generation)

    def _discard_published(self, published: tuple[UUID, int] | None) -> None:
        if published is None:
            return
        try:
            self.blobs.remove(
                self.blobs.backend,
                f"s78/{published[0].hex}.{published[1]}",
            )
        except Exception as cleanup:
            raise OriginalStorageUnavailable(
                "database transaction failed and MinIO compensation failed "
                f"for object {published[0].hex}.{published[1]}"
            ) from cleanup

    async def upload(
        self,
        filename: str,
        content: bytes,
        *,
        kb_ids: list[UUID],
        confidential: bool,
        target_stage: DocumentStage | None,
        analyze_images: bool | None = None,
    ) -> dict:
        staged = await self.blobs.stage(filename, content)
        published: tuple[UUID, int] | None = None
        document_id, source_id = uuid4(), uuid4()
        run_view: dict | None = None
        try:
            async with self.api.transaction():
                stage, analyze_images = await self._resolve_options(target_stage, analyze_images)
                await self._validate_confidentiality(confidential)
                targets = await self._validate_kbs(kb_ids)
                content_id, published = await self._register_content(staged)
                processing_doc = await self._anchor(content_id, staged.name)
                await self.db.execute(text("""
                    INSERT INTO v5_documents(
                        document_id,processing_doc_id,owner_id,name,extension,
                        mime_type,size_bytes,sha256,latest_source_revision,
                        current_source_version_id,confidential,state,
                        created_at,updated_at,rev
                    ) VALUES(
                        :document,:processing,:owner,:name,:extension,:mime,
                        :size,:sha,1,NULL,:confidential,'active',
                        clock_timestamp(),clock_timestamp(),0
                    )
                """), {
                    "document": document_id,
                    "processing": processing_doc,
                    "owner": self.api.owner,
                    "name": staged.name,
                    "extension": staged.extension,
                    "mime": staged.mime_type,
                    "size": staged.size_bytes,
                    "sha": staged.sha256,
                    "confidential": confidential,
                })
                await self.db.execute(text("""
                    INSERT INTO v5_document_source_versions(
                        source_version_id,document_id,processing_doc_id,revision,
                        content_id,filename,extension,mime_type,size_bytes,sha256,
                        target_stage,state,created_by,created_at
                    ) VALUES(
                        :source,:document,:processing,1,:content,:name,:extension,
                        :mime,:size,:sha,:stage,'active',:actor,clock_timestamp()
                    )
                """), {
                    "source": source_id,
                    "document": document_id,
                    "processing": processing_doc,
                    "content": content_id,
                    "name": staged.name,
                    "extension": staged.extension,
                    "mime": staged.mime_type,
                    "size": staged.size_bytes,
                    "sha": staged.sha256,
                    "stage": stage.value,
                    "actor": self.api.owner,
                })
                await self.db.execute(text("""
                    UPDATE v5_documents SET current_source_version_id=:source
                     WHERE document_id=:document
                """), {"source": source_id, "document": document_id})
                for kb_id in targets:
                    await self.db.execute(text("""
                        INSERT INTO v5_document_kb_links(
                            document_id,kb_id,added_by,state,created_at
                        ) VALUES(
                            :document,:kb,:actor,'active',clock_timestamp()
                        )
                    """), {
                        "document": document_id,
                        "kb": kb_id,
                        "actor": self.api.owner,
                    })
                run_view = await self._start_processing(
                    document_id, source_id, stage, analyze_images, upload_kbs=targets,
                )
        except Exception:
            self._discard_published(published)
            if published is None:
                self.blobs.discard_staged(staged)
            raise
        return {
            "document_id": document_id,
            "source_version_id": source_id,
            "confidential": confidential,
            "target_stage": stage.value,
            "upload_state": "uploaded",
            "upload_status": (
                "原始文件已上传，处理任务已自动进入队列"
                if run_view is not None
                else "原始文件已上传，等待后续处理"
            ),
            "kb_ids": [str(item) for item in targets],
            "auto_started": run_view is not None,
            "run_id": run_view["run_id"] if run_view is not None else None,
            "run_number": run_view["run_number"] if run_view is not None else None,
        }

    async def replace(
        self,
        document_id: UUID,
        filename: str,
        content: bytes,
        *,
        kb_id: UUID | None,
        target_stage: DocumentStage | None,
        analyze_images: bool | None = None,
    ) -> dict:
        staged = await self.blobs.stage(filename, content)
        source_id = uuid4()
        published: tuple[UUID, int] | None = None
        run_view: dict | None = None
        try:
            async with self.api.transaction():
                stage, analyze_images = await self._resolve_options(target_stage, analyze_images)
                doc, _ = await self.access.resolve_document_context(
                    document_id, kb_id, action="manage", lock=True,
                )
                content_id, published = await self._register_content(
                    staged,
                    current_source_version_id=doc["current_source_version_id"],
                )
                revision = int(doc["latest_source_revision"]) + 1
                await self.db.execute(text("""
                    INSERT INTO v5_document_source_versions(
                        source_version_id,document_id,processing_doc_id,revision,
                        content_id,filename,extension,mime_type,size_bytes,sha256,
                        target_stage,state,created_by,created_at
                    ) VALUES(
                        :source,:document,:processing,:revision,:content,:name,
                        :extension,:mime,:size,:sha,:stage,'active',:actor,
                        clock_timestamp()
                    )
                """), {
                    "source": source_id,
                    "document": document_id,
                    "processing": doc["processing_doc_id"],
                    "revision": revision,
                    "content": content_id,
                    "name": staged.name,
                    "extension": staged.extension,
                    "mime": staged.mime_type,
                    "size": staged.size_bytes,
                    "sha": staged.sha256,
                    "stage": stage.value,
                    "actor": self.api.owner,
                })
                await self.db.execute(text("""
                    UPDATE v5_documents
                       SET current_source_version_id=:source,
                           latest_source_revision=:revision,name=:name,
                           extension=:extension,mime_type=:mime,
                           size_bytes=:size,sha256=:sha,
                           updated_at=clock_timestamp(),rev=rev+1
                     WHERE document_id=:document
                """), {
                    "source": source_id,
                    "revision": revision,
                    "name": staged.name,
                    "extension": staged.extension,
                    "mime": staged.mime_type,
                    "size": staged.size_bytes,
                    "sha": staged.sha256,
                    "document": document_id,
                })
                await self.db.execute(text("""
                    UPDATE kb_documents d SET content_id=:content,name=:name,
                           rev=d.rev+1
                      FROM v5_documents v
                     WHERE v.document_id=:document
                       AND d.kb_document_id=v.processing_doc_id
                """), {
                    "content": content_id,
                    "name": staged.name,
                    "document": document_id,
                })
                run_view = await self._start_processing(
                    document_id, source_id, stage, analyze_images,
                    upload_kbs=(kb_id,) if kb_id else (),
                )
        except Exception:
            self._discard_published(published)
            if published is None:
                self.blobs.discard_staged(staged)
            raise
        return {
            "document_id": document_id,
            "source_version_id": source_id,
            "target_stage": stage.value,
            "upload_state": "uploaded",
            "upload_status": (
                "原始文件已上传，处理任务已自动进入队列"
                if run_view is not None
                else "原始文件已上传，等待后续处理"
            ),
            "auto_started": run_view is not None,
            "run_id": run_view["run_id"] if run_view is not None else None,
            "run_number": run_view["run_number"] if run_view is not None else None,
        }

    async def source_versions(
        self, document_id: UUID, kb_id: UUID | None,
    ) -> list[dict]:
        async with self.api.transaction():
            await self.access.resolve_document_context(document_id, kb_id)
            rows = (await self.db.execute(text("""
                SELECT source_version_id,revision,filename,extension,mime_type,
                       size_bytes,sha256,target_stage,created_at,
                       (source_version_id=(
                         SELECT current_source_version_id FROM v5_documents
                          WHERE document_id=:document
                       )) AS current
                  FROM v5_document_source_versions
                 WHERE document_id=:document
                 ORDER BY revision DESC
            """), {"document": document_id})).mappings().all()
        result = []
        for row in rows:
            item = dict(row)
            item["sha256"] = bytes(item["sha256"]).hex()
            result.append(item)
        return result

    async def source_content(
        self, document_id: UUID, source_version_id: UUID, kb_id: UUID | None,
    ) -> tuple[dict, bytes]:
        async with self.api.transaction():
            await self.access.resolve_document_context(document_id, kb_id)
            row = (await self.db.execute(text("""
                SELECT s.*,o.backend,o.object_key,o.object_version
                  FROM v5_document_source_versions s
                  JOIN contents c ON c.content_id=s.content_id
                  JOIN stored_objects o ON o.object_id=c.object_id
                       AND o.generation=c.generation
                 WHERE s.document_id=:document
                   AND s.source_version_id=:source
                   AND c.domain=:domain AND o.backend='minio' AND o.state='live'
            """), {
                "document": document_id,
                "source": source_version_id,
                "domain": DOMAIN,
            })).mappings().one_or_none()
        if row is None:
            raise LookupError(source_version_id)
        raw = await self.blobs.read_bytes_async(
            row["backend"],
            row["object_key"],
            expected_sha256=bytes(row["sha256"]),
            expected_size=row["size_bytes"],
        )
        return {
            "filename": row["filename"],
            "extension": row["extension"],
            "mime_type": row["mime_type"],
            "source_version_id": str(source_version_id),
        }, raw

    async def history(self, document_id: UUID, kb_id: UUID | None) -> list[dict]:
        from app.services.processing_events import HISTORY_ALLOWED, executor_label, resolve_actor_map

        async with self.api.transaction():
            resolved = await self.access.resolve_document_context(document_id, kb_id)
            if kb_id is not None and not resolved[1].is_super_admin:
                if not await self.db.scalar(text(f"""
                    SELECT {HISTORY_ALLOWED}
                      FROM v5_documents d JOIN v5_document_kb_links l USING (document_id)
                     WHERE d.document_id=:doc AND l.kb_id=:kb AND l.state='active'
                """), {"doc": document_id, "kb": kb_id, "actor": self.api.owner}):
                    raise LookupError(document_id)
            source_rows = (await self.db.execute(text("""
                SELECT source_version_id,revision,filename,target_stage,created_at,created_by
                  FROM v5_document_source_versions
                 WHERE document_id=:document
                 ORDER BY created_at DESC, revision DESC
            """), {"document": document_id})).mappings().all()
            event_rows = (await self.db.execute(text("""
                SELECT event_id, source_version_id, job_id, run_number, stage,
                       attempt_number, event_type, state, actor_id, executor_type,
                       duration_ms, error_code, error_message, detail, created_at
                  FROM v5_document_processing_events
                 WHERE document_id=:document
                 ORDER BY created_at DESC, event_id DESC
            """), {"document": document_id})).mappings().all()
            # A run may still be queued without any processing events. Read its
            # authoritative state and all actual attempts in one document query.
            jobs = (await self.db.execute(text("""
                SELECT j.job_id, j.source_version_id, j.run_number, j.run_kind,
                       j.parent_job_id, j.requested_by, j.state, j.target_stage,
                       j.created_at, j.started_at, j.finished_at,
                       e.details->>'purpose' AS purpose,
                       s.stage_row_id, s.stage, s.state AS stage_state,
                       a.attempt_row_id, a.attempt_number,
                       a.state AS attempt_state, a.started_at AS attempt_start,
                       a.finished_at AS attempt_end, a.duration_ms, a.error_code
                  FROM v5_document_update_jobs j
                  LEFT JOIN v5_document_processing_entries e ON e.entry_id=j.entry_id
                  LEFT JOIN v5_document_run_stages s ON s.job_id=j.job_id
                       AND s.document_id=j.document_id AND s.source_version_id=j.source_version_id
                  LEFT JOIN v5_document_run_attempts a ON a.job_id=j.job_id
                       AND a.stage_row_id=s.stage_row_id
                       AND a.document_id=j.document_id AND a.source_version_id=j.source_version_id
                 WHERE j.document_id=:document
                 ORDER BY j.job_id, a.started_at, a.attempt_row_id
            """), {"document": document_id})).mappings().all()
            actor_ids = {j["requested_by"] for j in jobs if j["requested_by"]}
            for row in source_rows:
                if isinstance(row["created_by"], UUID):
                    actor_ids.add(row["created_by"])
            for row in event_rows:
                if isinstance(row["actor_id"], UUID):
                    actor_ids.add(row["actor_id"])
            actors = await resolve_actor_map(self.db, actor_ids)

        from app.services.task_center import _duration_ms

        revisions = {s["source_version_id"]: s["revision"] for s in source_rows}
        summaries = {}
        for row in jobs:
            job_id = row["job_id"]
            if job_id not in summaries:
                summaries[job_id] = {
                    "event_id": f"job:{job_id}", "kind": "processing_job",
                    **{key: row[key] for key in (
                        "job_id", "source_version_id", "run_number", "run_kind",
                        "parent_job_id", "state", "target_stage", "created_at",
                        "started_at", "finished_at",
                    )},
                    **actors.get(row["requested_by"], {"actor_type": "unknown"}),
                    "revision": revisions.get(row["source_version_id"]),
                    "duration_ms": _duration_ms(row["started_at"], row["finished_at"]),
                    "attempts": [], "skipped_stages": [],
                    "detail": {"embedding_refresh": row["purpose"] == "embedding_refresh"},
                }
            if row["stage_state"] == "skipped" and not row["attempt_row_id"]:
                summaries[job_id]["skipped_stages"].append(row["stage"])
            if row["attempt_row_id"]:
                summaries[job_id]["attempts"].append({
                    **{key: row[key] for key in (
                        "stage_row_id", "attempt_row_id", "stage", "attempt_number",
                        "duration_ms", "error_code",
                    )},
                    "state": row["attempt_state"], "started_at": row["attempt_start"],
                    "finished_at": row["attempt_end"],
                })
        events = list(summaries.values())
        for item in source_rows:
            creator = item["created_by"]
            actor = actors.get(creator) if isinstance(creator, UUID) else None
            actor = actor or {"actor_type": "unknown", "actor_name": "未知账号", "actor_employee_id": None}
            events.append({
                "event_id": f"source:{item['source_version_id']}",
                "source_version_id": item["source_version_id"],
                "revision": item["revision"],
                "kind": "replace" if item["revision"] > 1 else "upload",
                "state": "uploaded",
                "created_at": item["created_at"],
                "parent_id": None,
                "actor_type": actor["actor_type"],
                "actor_name": actor["actor_name"],
                "actor_employee_id": actor["actor_employee_id"],
                "executor_type": "user",
                "executor_label": executor_label("user"),
                "job_id": None,
                "run_number": None,
                "attempt_number": None,
                "stage": "UPLOAD",
                "duration_ms": None,
                "error_code": None,
                "error_message": None,
                "detail": {
                    "revision": item["revision"],
                    "filename": item["filename"],
                    "target_stage": item["target_stage"],
                    "completed_stage": "UPLOAD",
                },
            })
        for item in event_rows:
            aid = item["actor_id"]
            if aid is None and item["executor_type"] == "system":
                actor = {"actor_type": "system", "actor_name": "系统", "actor_employee_id": None}
            else:
                actor = actors.get(aid) or {"actor_type": "unknown", "actor_name": "未知账号", "actor_employee_id": None}
            exec_type = item["executor_type"] or "system"
            events.append({
                "event_id": f"event:{item['event_id']}",
                "kind": item["event_type"],
                "source_version_id": item["source_version_id"],
                "revision": revisions.get(item["source_version_id"]),
                "state": item["state"],
                "created_at": item["created_at"],
                "parent_id": str(item["job_id"]) if item["job_id"] else None,
                "actor_type": actor["actor_type"],
                "actor_name": actor["actor_name"],
                "actor_employee_id": actor["actor_employee_id"],
                "executor_type": exec_type,
                "executor_label": executor_label(exec_type),
                "job_id": item["job_id"],
                "run_number": item["run_number"],
                "attempt_number": item["attempt_number"],
                "stage": item["stage"],
                "duration_ms": item["duration_ms"],
                "error_code": item["error_code"],
                "error_message": item["error_message"],
                "detail": item["detail"] if isinstance(item["detail"], dict) else {},
            })
        events.sort(key=lambda e: (e["created_at"], e["event_id"]), reverse=True)
        return events

    async def update_confidentiality(
        self,
        document_id: UUID,
        kb_id: UUID | None,
        *,
        confidential: bool,
        confirm: bool,
    ) -> dict:
        if not confirm:
            raise UploadConflict("confidentiality change requires confirmation")
        async with self.api.transaction():
            doc, _ = await self.access.resolve_document_context(
                document_id, kb_id, action="manage", lock=True,
            )
            if not await self.access.can_manage_document_confidentiality():
                raise UploadPermissionDenied(
                    "current account lacks global confidentiality qualification"
                )
            previous = bool(doc["confidential"])
            if previous != confidential:
                await self.db.execute(text("""
                    UPDATE v5_documents
                       SET confidential=:value,updated_at=clock_timestamp(),
                           rev=rev+1
                     WHERE document_id=:document
                """), {"value": confidential, "document": document_id})
                await self.db.execute(text("""
                    INSERT INTO identity_audit_events(
                        event_id,actor_id,action,outcome,details
                    ) VALUES(
                        :event,:actor,'document.confidentiality.change','allow',
                        CAST(:details AS jsonb)
                    )
                """), {
                    "event": uuid4(),
                    "actor": self.api.owner,
                    "details": json.dumps({
                        "document_id": str(document_id),
                        "previous": previous,
                        "current": confidential,
                    }, separators=(",", ":")),
                })
        async with self.api.transaction():
            return await self.access.workspace(document_id, kb_id)

    async def set_retrieval_enabled(
        self,
        document_id: UUID,
        kb_id: UUID,
        *,
        retrieval_enabled: bool,
    ) -> dict:
        async with self.api.transaction():
            await self.access.resolve_document_context(
                document_id, kb_id, action="manage", lock=True,
            )
            previous = await self.db.scalar(text("""
                SELECT retrieval_enabled
                  FROM v5_document_kb_links
                 WHERE document_id=:document AND kb_id=:kb AND state='active'
                 FOR UPDATE
            """), {"document": document_id, "kb": kb_id})
            if previous is None:
                raise LookupError(document_id)
            if bool(previous) != retrieval_enabled:
                await self.db.execute(text("""
                    UPDATE v5_document_kb_links
                       SET retrieval_enabled=:enabled
                     WHERE document_id=:document AND kb_id=:kb AND state='active'
                """), {
                    "enabled": retrieval_enabled,
                    "document": document_id,
                    "kb": kb_id,
                })
                await self.db.execute(text("""
                    UPDATE v5_knowledge_bases
                       SET updated_at=clock_timestamp(),rev=rev+1,
                           policy_epoch=policy_epoch+1
                     WHERE kb_id=:kb
                """), {"kb": kb_id})
                await self.db.execute(text("""
                    INSERT INTO identity_audit_events(
                        event_id,actor_id,action,outcome,details
                    ) VALUES(
                        :event,:actor,'document.retrieval.change','allow',
                        CAST(:details AS jsonb)
                    )
                """), {
                    "event": uuid4(),
                    "actor": self.api.owner,
                    "details": json.dumps({
                        "document_id": str(document_id),
                        "kb_id": str(kb_id),
                        "previous": bool(previous),
                        "current": retrieval_enabled,
                    }, separators=(",", ":")),
                })
        async with self.api.transaction():
            return await self.access.workspace(document_id, kb_id)

    async def link_kb(self, document_id: UUID, kb_id: UUID) -> dict:
        async with self.api.transaction():
            await self.access.require_linkable_document(
                document_id, kb_id, lock=True,
            )
            state = await self.db.scalar(text("""
                SELECT state FROM v5_document_kb_links
                 WHERE document_id=:document AND kb_id=:kb
                 FOR UPDATE
            """), {"document": document_id, "kb": kb_id})
            if state == "active":
                return {
                    "document_id": document_id,
                    "kb_id": kb_id,
                    "state": "already_linked",
                }
            if state == "removing":
                await self.db.execute(text("""
                    UPDATE v5_document_kb_links
                       SET state='active',retrieval_enabled=true
                     WHERE document_id=:document AND kb_id=:kb
                """), {"document": document_id, "kb": kb_id})
            else:
                await self.db.execute(text("""
                    INSERT INTO v5_document_kb_links(
                        document_id,kb_id,added_by,state,created_at
                    ) VALUES(:document,:kb,:actor,'active',clock_timestamp())
                """), {
                    "document": document_id,
                    "kb": kb_id,
                    "actor": self.api.owner,
                })
            return {
                "document_id": document_id,
                "kb_id": kb_id,
                "state": "linked",
            }

    async def unlink_kb(
        self, document_id: UUID, kb_id: UUID, context_kb_id: UUID | None,
    ) -> None:
        async with self.api.transaction():
            super_admin = await self.access.is_super_admin()
            if not super_admin:
                if context_kb_id != kb_id:
                    raise UploadPermissionDenied(
                        "the target KB must match the document context"
                    )
                await self.access.resolve_document_context(
                    document_id, context_kb_id, action="manage", lock=True,
                )
            elif await self.db.scalar(select(KnowledgeBase.kb_id).where(
                    KnowledgeBase.kb_id == kb_id)) is None:
                raise LookupError(kb_id)
            result = await self.db.execute(text("""
                UPDATE v5_document_kb_links SET state='removing'
                 WHERE document_id=:document AND kb_id=:kb AND state='active'
            """), {"document": document_id, "kb": kb_id})
            if result.rowcount != 1:
                raise LookupError(document_id)
