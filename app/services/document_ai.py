"""Versioned document cards on the existing document ACL, jobs and managed gateway."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy import text

from app.repositories import versions
from app.services import document_ai_generation as generation
from app.services.authentication import PrincipalContext
from app.services.document_access import DocumentAccessService, DocumentContextRequired, DocumentWriteDenied
from app.services.document_ai_read import FIELDS, can_process, info, projection
from app.services.document_management import DocumentConflict
from app.services.document_stages import DocumentStage, is_stage_open
from app.services.model_registry import ModelError
from app.services.parse_bundle import Bundles


class Blocked(RuntimeError):
    """Fixed public reason code only."""


async def _authorize(api, doc_id, kb_id, *, lock=False, processing=False):
    access = DocumentAccessService(api)
    if lock:
        state = await api.db.scalar(text("SELECT state FROM v5_documents WHERE document_id=:doc FOR UPDATE"),
                                    {"doc": doc_id})
        if state == "deleting":
            raise Blocked("DELETED")
    try:
        await access.resolve_document_context(doc_id, kb_id)
        _, context = await access.resolve_document_context(doc_id, kb_id, action="manage")
    except (LookupError, DocumentContextRequired):
        raise Blocked("FORBIDDEN") from None
    if not context.can_manage or not await access.can_manage_all_active_kbs(doc_id):
        raise Blocked("FORBIDDEN")
    if processing and not await can_process(api, doc_id, super_admin=context.is_super_admin):
        raise Blocked("FORBIDDEN")
    return await projection(api.db, doc_id)


async def edit(api, doc_id, kb_id, body):
    changes = body.model_dump(exclude_unset=True, include=set(FIELDS))
    async with api.transaction():
        try:
            row = await _authorize(api, doc_id, kb_id, lock=True)
        except Blocked:
            raise DocumentWriteDenied from None
        if row["revision"] != body.revision or row["markdown_id"] != body.markdown_version_id:
            raise DocumentConflict("VERSION_CHANGED")
        fields = dict(row["fields"] or {})
        for key, value in changes.items():
            if value is not None:
                fields[key] = value
            elif key not in (row["result"] or {}):
                raise DocumentConflict("NO_AI_RESULT")
            else:
                fields.pop(key, None)
        await api.db.execute(text("""
            INSERT INTO v5_document_ai_edits (document_id,markdown_id,fields,revision,edited_by)
            VALUES (:doc,:md,CAST(:fields AS jsonb),1,:actor)
            ON CONFLICT (document_id) DO UPDATE SET fields=excluded.fields,markdown_id=excluded.markdown_id,
                revision=v5_document_ai_edits.revision+1,edited_by=excluded.edited_by,edited_at=clock_timestamp()
        """), {"doc": doc_id, "md": row["markdown_id"], "fields": json.dumps(fields), "actor": api.owner})
        await api.db.execute(text("""
            INSERT INTO identity_audit_events(event_id,actor_id,action,outcome,details)
            VALUES(:id,:actor,'document.ai.edit','allow',CAST(:details AS jsonb))
        """), {"id": uuid4(), "actor": api.owner, "details": json.dumps({
            "document_id": str(doc_id), "changed": sorted(changes), "protected": sorted(fields),
        })})
        return info(await projection(api.db, doc_id), manage=True)


def _eligible(row, mode):
    if row["state"] in ("queued", "running"):
        raise Blocked("IN_PROGRESS")
    if not row["markdown_id"]:
        raise Blocked("NO_MARKDOWN")
    if row["restricted"] or not is_stage_open(DocumentStage.MARKDOWN):
        raise Blocked("RESTRICTED")
    if len(row["fields"] or {}) == len(FIELDS):
        raise Blocked("PROTECTED")
    if mode == "missing":
        if row["result"]:
            raise Blocked("COMPLETE")
        if row["sent"]:
            raise Blocked("UNCERTAIN")


def _prepare(originals, row, binding):
    obj = SimpleNamespace(backend=row["backend"], object_key=row["object_key"],
                          checksum=bytes(row["checksum"]), size=row["size"])
    try:
        data, proof = versions.read(Bundles(originals), obj)
        proof.check()
        if data.startswith(b"PK\x03\x04"):
            markdown, _, _ = versions.unpack(SimpleNamespace(id=row["markdown_id"], data=data))
        else:
            markdown = data.decode("utf-8")
    except Exception:
        raise Blocked("MARKDOWN_UNAVAILABLE") from None
    try:
        return generation.prepare(markdown, binding, original_title=row["name"])
    except ModelError as exc:
        raise Blocked("TOO_SHORT" if str(exc) == "DOCUMENT_AI_TOO_SHORT" else "MODEL_UNAVAILABLE") from None


async def _enqueue(api, doc_id, kb_id, mode, row, binding):
    from app.services.task_center import enqueue_document_ai

    job_id = uuid4()
    await enqueue_document_ai(api.db, document_id=doc_id, source_version_id=row["source_version_id"],
                              actor_id=api.owner, job_id=job_id,
                              details={"markdown_version_id": str(row["markdown_id"])})
    await api.db.execute(text("""
        INSERT INTO v5_document_ai_runs(job_id,document_id,source_version_id,markdown_id,kb_id,actor_epoch,mode,binding)
        VALUES(:job,:doc,:sv,:md,:kb,:epoch,:mode,CAST(:binding AS jsonb))
    """), {"job": job_id, "doc": doc_id, "sv": row["source_version_id"], "md": row["markdown_id"],
           "kb": kb_id, "epoch": api.actor.auth_epoch, "mode": mode, "binding": json.dumps(binding)})
    return job_id


async def batch(api, request):
    items = []
    binding = None
    for doc_id in dict.fromkeys(request.document_ids):
        reason = job_id = None
        try:
            async with api.transaction():
                row = await _authorize(api, doc_id, request.kb_id, processing=True)
                _eligible(row, request.mode)
                if binding is None:
                    binding = await generation.freeze(api.db)
            # Verify the sealed object, not just an artifact id, outside the transaction.
            await asyncio.to_thread(_prepare, api.store, row, binding)
            async with api.transaction():
                current = await _authorize(api, doc_id, request.kb_id, lock=not request.dry_run, processing=True)
                _eligible(current, request.mode)
                if current["markdown_id"] != row["markdown_id"]:
                    raise Blocked("VERSION_CHANGED")
                if not request.dry_run:
                    job_id = await _enqueue(api, doc_id, request.kb_id, request.mode, current, binding)
        except Blocked as exc:
            reason = str(exc)
            if reason in ("FORBIDDEN", "DELETED"):
                # Only the authorized deletion actor can distinguish a tombstone from an ACL denial.
                reason = "FORBIDDEN"
                async with api.transaction():
                    if await DocumentAccessService(api).is_super_admin() and await api.db.scalar(text("""
                        SELECT EXISTS (SELECT FROM v5_document_deletions
                                        WHERE document_id=:doc AND actor_id=:actor)
                    """), {"doc": doc_id, "actor": api.owner}):
                        reason = "DELETED"
        except ModelError:
            reason = "MODEL_UNAVAILABLE"
        items.append({"document_id": doc_id, "reason": reason, "job_id": job_id})
    skipped = sum(item["reason"] is not None for item in items)
    return dict(total=len(items), eligible=len(items)-skipped, skipped=skipped, items=items)


async def _worker_api(db, actor_id, originals, epoch=None):
    from app.services.document_update_worker import _JobAssets

    actor = (await db.execute(text("""
        SELECT p.auth_epoch,u.role FROM principals p JOIN user_accounts u ON p.principal_id=u.user_id
         WHERE p.principal_id=:actor AND p.status='active' AND p.kind='user' AND u.status='ACTIVE'
           AND u.role IN ('ADMIN','SUPER_ADMIN') FOR SHARE OF p
    """), {"actor": actor_id})).one_or_none()
    if actor is None or (epoch is not None and actor.auth_epoch != epoch):
        raise Blocked("FORBIDDEN")
    return _JobAssets(db, PrincipalContext(actor_id, actor.auth_epoch, role=actor.role), originals)


async def auto_enqueue_document_ai(db, *, actor_id, document_id, markdown_version_id, originals, kb_id=None):
    """Called only for newly accepted uploads after Markdown and requested captions."""
    api = await _worker_api(db, actor_id, originals)
    if kb_id is None and api.actor.role == "ADMIN":
        kb_id = await DocumentAccessService(api).first_manageable_kb_id(document_id)
    row = await _authorize(api, document_id, kb_id, lock=True, processing=True)
    if row["markdown_id"] != markdown_version_id:
        raise Blocked("VERSION_CHANGED")
    if row["last_md"] == markdown_version_id:
        return
    _eligible(row, "missing")
    binding = await generation.freeze(db)
    return await _enqueue(api, document_id, kb_id, "missing", row, binding)


async def _leased(db, job, token, originals):
    run = (await db.execute(text("""
        SELECT r.* FROM v5_document_ai_runs r JOIN v5_document_update_jobs j USING(job_id)
         WHERE j.job_id=:job AND j.run_kind='document_ai' AND j.state='running'
           AND j.lease_token=:token AND j.lease_expires_at>clock_timestamp()
           AND j.cancellation_requested_at IS NULL AND j.requested_by=:actor
           AND j.document_id=r.document_id AND j.source_version_id=r.source_version_id
         FOR UPDATE OF j,r
    """), {"job": job["job_id"], "token": token, "actor": job["requested_by"]})).mappings().one_or_none()
    if run is None:
        raise Blocked("LEASE_LOST")
    api = await _worker_api(db, job["requested_by"], originals, run["actor_epoch"])
    row = await _authorize(api, run["document_id"], run["kb_id"], lock=True, processing=True)
    if (row["markdown_id"], row["source_version_id"]) != (run["markdown_id"], run["source_version_id"]):
        raise Blocked("VERSION_CHANGED")
    if row["restricted"] or not is_stage_open(DocumentStage.MARKDOWN):
        raise Blocked("RESTRICTED")
    return run, row


async def execute_document_ai(factory, *, job, token, originals, on_success):
    async with factory.begin() as db:
        run, row = await _leased(db, job, token, originals)
        if run["result"]:
            await on_success(db)
            return
        if run["sent"]:
            raise Blocked("UNCERTAIN")
    messages = await asyncio.to_thread(_prepare, originals, row, run["binding"])

    async def before_send(attempt):
        # Commit the reservation before HTTP. A recovered lease can never replay it.
        async with factory.begin() as db:
            current, card = await _leased(db, job, token, originals)
            if len(card["fields"] or {}) == len(FIELDS):
                raise Blocked("PROTECTED")
            if current["sent"] != attempt-1 or attempt not in (1, 2):
                raise Blocked("UNCERTAIN")
            await db.execute(text("UPDATE v5_document_ai_runs SET sent=:attempt WHERE job_id=:job"),
                             {"attempt": attempt, "job": run["job_id"]})

    result = await generation.generate(factory, run["binding"], messages, document_id=run["document_id"],
                                       job_id=run["job_id"], actor_id=job["requested_by"], before_send=before_send)
    async with factory.begin() as db:
        current, _ = await _leased(db, job, token, originals)
        if not current["sent"] or current["result"]:
            raise Blocked("UNCERTAIN")
        # Overrides are joined at read time, even when saved while this call was in flight.
        await db.execute(text("""
            UPDATE v5_document_ai_runs SET result=CAST(:result AS jsonb),generated_at=clock_timestamp()
             WHERE job_id=:job
        """), {"job": run["job_id"], "result": json.dumps(result)})
        await on_success(db)
