"""V5-native Task Center service with real-time ACL and Processing Chain aggregation."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import text

from app.schemas.document_management import CaptionOptions
from app.services import processing_defaults as flow
from app.services.chunking import configuration as chunking
from app.services.document_access import DocumentAccessService
from app.services.document_ai_read import DENIES
from app.services.document_stages import (
    DocumentStage,
    EXECUTABLE_STAGES,
    complete_vector_target,
    get_max_open_stage,
    is_stage_open,
    require_open_stage,
    stage_index,
)
from app.services.processing_events import (
    HISTORY_ALLOWED,
    document_business_code,
    executor_label,
    record_processing_event,
    resolve_actor_map,
)


class TaskAccessDenied(RuntimeError):
    pass


class TaskNotFound(LookupError):
    pass


class TaskConflict(RuntimeError):
    pass


class TaskValidationError(ValueError):
    pass


def _duration_ms(started_at: datetime | None, finished_at: datetime | None) -> int | None:
    if started_at is None or finished_at is None:
        return None
    delta = (finished_at - started_at).total_seconds() * 1000.0
    return max(0, int(round(delta)))


def _dispatch_key(prefix: str, document_id: UUID, source_version_id: UUID, run_number: int) -> str:
    seed = f"{prefix}:{document_id}:{source_version_id}:{run_number}:{uuid4().hex}".encode()
    return f"v5-{prefix}:" + sha256(seed).hexdigest()


def _stage_filter_names(stage: str) -> set[str]:
    normalized = stage.strip().upper()
    if normalized == "VECTOR_INDEX":
        return {"EMBEDDING", "MILVUS", "PUBLISHED"}
    return {normalized}


def _build_stage_segments(
    source_created_at: datetime,
    target_stage: str,
    stage_rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    independent = target_stage == "DOCUMENT_AI"
    target_idx = None if independent else stage_index(target_stage)
    segments: list[dict[str, Any]] = [] if independent else [
        {
            "stage": "UPLOAD",
            "state": "pre_completed",
            "is_pre_stage": True,
            "attempt_count": 0,
            "reused": False,
            "reused_from_job_id": None,
            "reused_from_run_number": None,
            "artifact_count": 1,
            "started_at": source_created_at,
            "finished_at": source_created_at,
            "duration_ms": 0,
            "error_code": None,
            "error_message": None,
        }
    ]
    names = (target_stage,) if independent else (st.value for st in EXECUTABLE_STAGES)
    for name in names:
        row = stage_rows.get(name)
        if row is not None:
            artifacts = row["artifact_ids"] if isinstance(row["artifact_ids"], list) else []
            segments.append({
                "stage": name,
                "state": row["state"],
                "is_pre_stage": False,
                "attempt_count": int(row["attempt_count"] or 0),
                "reused": bool(row["reused"]),
                "reused_from_job_id": row["reused_from_job_id"],
                "reused_from_run_number": row["reused_from_run_number"],
                "artifact_count": len(artifacts),
                "started_at": row["started_at"],
                "finished_at": row["finished_at"],
                "duration_ms": row["duration_ms"],
                "error_code": row["error_code"],
                "error_message": row["error_message"],
                "detail": (
                    row.get("detail")
                    if isinstance(row.get("detail"), dict) else {}
                ),
            })
        else:
            involved = target_idx is None or stage_index(name) <= target_idx
            segments.append({
                "stage": name,
                "state": "pending" if involved else "uninvolved",
                "is_pre_stage": False,
                "attempt_count": 0,
                "reused": False,
                "reused_from_job_id": None,
                "reused_from_run_number": None,
                "artifact_count": 0,
                "started_at": None,
                "finished_at": None,
                "duration_ms": None,
                "error_code": None,
                "error_message": None,
                "detail": {},
            })
    return segments


def _derive_current_stage(job: dict[str, Any], segments: list[dict[str, Any]]) -> str:
    if job["target_stage"] == "DOCUMENT_AI":
        return "DOCUMENT_AI"
    for seg in segments:
        if seg["is_pre_stage"]:
            continue
        if seg["state"] in ("running", "failed", "queued"):
            return seg["stage"]
    last_done = "UPLOAD"
    for seg in segments:
        if seg["state"] in ("pre_completed", "succeeded", "reused"):
            last_done = seg["stage"]
    if job["state"] == "succeeded":
        return job["target_stage"]
    return last_done


async def _next_run_number(db, doc_id: UUID, sv_id: UUID) -> int:
    # The worker can now create a sibling job concurrently with a human.
    # Serialize numbering without granting UPDATE on source versions to the worker.
    await db.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key,0))"),
                     {"key": f"v5:run-number:{sv_id}"})
    return 1 + int(await db.scalar(text("""
        SELECT COALESCE(MAX(run_number), 0) FROM v5_document_update_jobs
         WHERE document_id=:doc AND source_version_id=:sv
    """), {"doc": doc_id, "sv": sv_id}) or 0)


async def _insert_run(
    db, *, doc_id: UUID, sv_id: UUID, job_id: UUID, actor_id: UUID, run_number: int,
    run_kind: str, start_stage: str, target_stage: str, details_payload: dict,
    parent_job_id: UUID | None = None, force_rebuild: bool = False,
):
    entry_id = uuid4()
    dispatch = _dispatch_key(run_kind, doc_id, sv_id, run_number)
    await db.execute(
        text("""
            INSERT INTO v5_document_processing_entries(
                entry_id, document_id, source_version_id, kind, request_key,
                state, details, requested_by, created_at, updated_at
            ) VALUES (
                :entry, :doc, :sv, :kind, :req_key, 'queued',
                CAST(:details AS jsonb), :actor, clock_timestamp(), clock_timestamp()
            )
        """),
        {
            "entry": entry_id,
            "doc": doc_id,
            "sv": sv_id,
            "kind": run_kind,
            "req_key": dispatch,
            "details": json.dumps(details_payload),
            "actor": actor_id,
        },
    )
    return (
        await db.execute(
            text("""
                INSERT INTO v5_document_update_jobs(
                    job_id, document_id, entry_id, source_version_id, dispatch_key,
                    missing, state, requested_by, run_number, run_kind, parent_job_id,
                    start_stage, target_stage, force_rebuild, stage_summary, created_at
                ) VALUES (
                    :job, :doc, :entry, :sv, :dispatch, '[]'::jsonb, 'queued',
                    :actor, :run_number, :run_kind, :parent, :start_stage,
                    :target_stage, :force_rebuild, '{}'::jsonb, clock_timestamp()
                )
                RETURNING job_id, document_id, source_version_id, run_number, run_kind,
                          parent_job_id, start_stage, target_stage, force_rebuild,
                          state, last_error, requested_by, attempt_count,
                          cancellation_requested_at, created_at, started_at, finished_at
            """),
            {
                "job": job_id,
                "doc": doc_id,
                "entry": entry_id,
                "sv": sv_id,
                "dispatch": dispatch,
                "actor": actor_id,
                "run_number": run_number,
                "run_kind": run_kind,
                "parent": parent_job_id,
                "start_stage": start_stage,
                "target_stage": target_stage,
                "force_rebuild": force_rebuild,
            },
        )
    ).mappings().one()


async def enqueue_document_ai(
    db, *, document_id: UUID, source_version_id: UUID, actor_id: UUID,
    job_id: UUID, details: dict,
) -> UUID:
    """Called after authorization and deduplication in the caller's transaction."""
    number = await _next_run_number(db, document_id, source_version_id)
    await _insert_run(
        db, doc_id=document_id, sv_id=source_version_id, job_id=job_id, actor_id=actor_id,
        run_number=number, run_kind="document_ai", start_stage="DOCUMENT_AI",
        target_stage="DOCUMENT_AI", details_payload=details,
    )
    await db.execute(text("""
        INSERT INTO v5_document_run_stages(
            stage_row_id, job_id, document_id, source_version_id, stage, state
        ) VALUES (:id, :job, :doc, :source, 'DOCUMENT_AI', 'queued')
    """), {"id": uuid4(), "job": job_id, "doc": document_id, "source": source_version_id})
    await record_processing_event(
        db, document_id=document_id, source_version_id=source_version_id, job_id=job_id,
        run_number=number, stage="DOCUMENT_AI", event_type="run.created", state="queued",
        actor_id=actor_id, executor_type="user", detail={"run_kind": "document_ai"},
    )
    return job_id


async def initialize_run_stages(
    db,
    *,
    job_id: UUID,
    document_id: UUID,
    source_version_id: UUID,
    target_stage: DocumentStage,
    start_stage: DocumentStage = DocumentStage.MARKDOWN,
    skip_before_start: bool = False,
    skip_images: bool = False,
) -> None:
    """Create initial v5_document_run_stages rows for all 5 executable stages."""
    start_idx = stage_index(start_stage)
    target_idx = stage_index(target_stage)
    for st in EXECUTABLE_STAGES:
        if skip_images and st == DocumentStage.VLM_CAPTION and stage_index(st) <= target_idx:
            initial_state = "skipped"
        elif skip_before_start and stage_index(st) < start_idx:
            initial_state = "skipped"
        elif st == start_stage:
            initial_state = "queued"
        else:
            initial_state = (
                "pending" if stage_index(st) <= target_idx else "uninvolved"
            )
        await db.execute(
            text("""
                INSERT INTO v5_document_run_stages(
                    stage_row_id, job_id, document_id, source_version_id,
                    stage, state, attempt_count, reused, artifact_ids, detail, updated_at
                ) VALUES (
                    :id, :job, :doc, :source, :stage, :state, 0, false,
                    '[]'::jsonb, '{}'::jsonb, clock_timestamp()
                )
                ON CONFLICT (job_id, stage) DO NOTHING
            """),
            {
                "id": uuid4(),
                "job": job_id,
                "doc": document_id,
                "source": source_version_id,
                "stage": st.value,
                "state": initial_state,
            },
        )


class TaskCenterService:
    """Task Center queries and run lifecycle operations scoped by V5 ACL."""

    def __init__(self, api):
        self.api = api
        self.db = api.db
        self.actor = api.actor
        self.access = DocumentAccessService(api)

    async def _require_admin_role(self) -> tuple[bool, bool]:
        """Enforce ADMIN or SUPER_ADMIN. USER is always rejected."""
        role = getattr(self.actor, "role", None)
        if role == "USER":
            raise TaskAccessDenied("USER role cannot access Task Center")
        is_sa = await self.access.is_super_admin()
        if not is_sa and role != "ADMIN":
            raise TaskAccessDenied("Task Center requires ADMIN or SUPER_ADMIN")
        can_conf = True if is_sa else await self.access.can_manage_document_confidentiality()
        return is_sa, can_conf

    async def _authorized_document_ids_sql(self, is_sa: bool, can_conf: bool) -> tuple[str, dict[str, Any]]:
        if is_sa:
            return "d.state = 'active'", {}
        from app.models.knowledge import KnowledgeBase
        from sqlalchemy import select

        manageable_kbs = list(
            (
                await self.db.execute(
                    select(KnowledgeBase.kb_id).where(
                        self.api.policy.library("add"),
                        ~KnowledgeBase.settings.has_key("internal_kind"),
                    )
                )
            ).scalars().all()
        )
        if not manageable_kbs:
            return "FALSE", {}
        clause = (
            "d.state = 'active' "
            f"AND {DENIES} "
            "AND EXISTS ("
            "  SELECT 1 FROM v5_document_kb_links l "
            "   WHERE l.document_id = d.document_id "
            "     AND l.state = 'active' "
            f"     AND {HISTORY_ALLOWED} "
            "     AND l.kb_id = ANY(:manageable_kbs)"
            ")"
        )
        params: dict[str, Any] = {"manageable_kbs": manageable_kbs, "actor": self.api.owner}
        if not can_conf:
            clause += " AND d.confidential = false"
        return clause, params

    async def _load_stages_for_jobs(self, job_ids: list[UUID]) -> dict[UUID, dict[str, dict[str, Any]]]:
        if not job_ids:
            return {}
        rows = (
            await self.db.execute(
                text("""
                    SELECT stage_row_id, job_id, stage, state, attempt_count,
                           reused, reused_from_job_id, reused_from_run_number,
                           artifact_ids, config_fingerprint, error_code, error_message,
                           started_at, finished_at, duration_ms, detail, updated_at
                      FROM v5_document_run_stages
                     WHERE job_id = ANY(:job_ids)
                """),
                {"job_ids": job_ids},
            )
        ).mappings().all()
        grouped: dict[UUID, dict[str, dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(row["job_id"], {})[row["stage"]] = dict(row)
        return grouped

    async def _load_entry_details(self, job_ids: list[UUID]) -> dict[UUID, dict[str, Any]]:
        if not job_ids:
            return {}
        rows = (await self.db.execute(
            text("""
                SELECT j.job_id,e.details
                  FROM v5_document_update_jobs j
                  JOIN v5_document_processing_entries e ON e.entry_id=j.entry_id
                 WHERE j.job_id = ANY(:job_ids)
            """),
            {"job_ids": job_ids},
        )).mappings().all()
        return {
            row["job_id"]: (
                row["details"] if isinstance(row["details"], dict) else {}
            )
            for row in rows
        }

    def _serialize_run(
        self,
        job: dict[str, Any],
        source_created_at: datetime,
        stage_rows: dict[str, dict[str, Any]],
        actors: dict[UUID, dict[str, Any]],
        *,
        is_latest: bool,
        parent_run_number: int | None,
        entry_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        segments = _build_stage_segments(source_created_at, job["target_stage"], stage_rows)
        req_by = job["requested_by"]
        initiator = actors.get(req_by) if isinstance(req_by, UUID) else None
        initiator = initiator or {"actor_type": "unknown", "actor_name": "未知账号", "actor_employee_id": None}
        total_attempts = sum(seg["attempt_count"] for seg in segments if not seg["is_pre_stage"])
        attempt_count = max(total_attempts, int(job["attempt_count"] or 0))
        details = entry_details if isinstance(entry_details, dict) else {}
        refresh = None
        if details.get("purpose") == "embedding_refresh":
            raw_refresh = details.get("refresh")
            if isinstance(raw_refresh, dict):
                refresh = raw_refresh
        return {
            "run_id": job["job_id"],
            "run_number": int(job["run_number"]),
            "run_label": f"R{job['run_number']}",
            "run_kind": job["run_kind"],
            "parent_run_id": job["parent_job_id"],
            "parent_run_number": parent_run_number,
            "is_latest": is_latest,
            "start_stage": job["start_stage"],
            "target_stage": job["target_stage"],
            "current_stage": _derive_current_stage(job, segments),
            "state": job["state"],
            "cancellation_requested": job["cancellation_requested_at"] is not None and job["state"] == "running",
            "force_rebuild": bool(job["force_rebuild"]),
            "attempt_count": attempt_count,
            "initiator": initiator,
            "executor_type": "worker",
            "executor_label": executor_label("worker"),
            "created_at": job["created_at"],
            "started_at": job["started_at"],
            "finished_at": job["finished_at"],
            "duration_ms": _duration_ms(job["started_at"], job["finished_at"]),
            "last_error": job["last_error"],
            "stages": segments,
            "refresh": refresh,
        }

    def _compute_chain_flags(
        self,
        *,
        latest_run: dict[str, Any] | None,
        entry_details: dict[str, Any] | None,
        has_active_run: bool,
        upload_target_stage: str,
        can_publish: bool,
        max_open: DocumentStage,
    ) -> dict[str, Any]:
        open_idx = stage_index(max_open)
        markdown_open = open_idx >= stage_index(DocumentStage.MARKDOWN)
        if latest_run is not None:
            status = latest_run["state"]
            target_stage = latest_run["target_stage"]
            current_stage = latest_run["current_stage"]
        else:
            upload_idx = stage_index(upload_target_stage)
            if upload_idx > 0 and upload_idx <= open_idx:
                status = "pending_start"
            else:
                status = "uploaded"
            target_stage = upload_target_stage
            current_stage = "UPLOAD"

        can_start = (latest_run is None or latest_run["state"] == "cancelled") and not has_active_run and markdown_open
        can_cancel = latest_run is not None and latest_run["state"] in ("queued", "running") and not latest_run["cancellation_requested"]
        if target_stage == "DOCUMENT_AI":
            return {
                "status": status, "target_stage": target_stage, "current_stage": current_stage,
                "can_cancel": can_cancel, "can_start": False, "can_continue": False,
                "can_retry": False, "can_reprocess": False, "can_publish": False,
            }
        can_retry = latest_run is not None and latest_run["state"] == "failed" and not has_active_run and markdown_open
        if can_retry:
            from app.services.structure_bundle import require_native_job
            try:
                require_native_job(entry_details, before_chunk=stage_index(target_stage) < stage_index(DocumentStage.CHUNK))
            except ValueError:
                can_retry = False
        can_continue = (
            latest_run is not None
            and latest_run["state"] == "succeeded"
            and not has_active_run
            and stage_index(latest_run["target_stage"]) < open_idx
        )
        can_reprocess = (
            latest_run is not None
            and latest_run["state"] in ("succeeded", "failed", "cancelled")
            and not has_active_run
            and markdown_open
        )
        return {
            "status": status,
            "target_stage": target_stage,
            "current_stage": current_stage,
            "can_start": can_start,
            "can_continue": can_continue,
            "can_retry": can_retry,
            "can_cancel": can_cancel,
            "can_reprocess": can_reprocess,
            "can_publish": can_publish,
        }

    async def list_chains(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        q: str | None = None,
        status: str | None = None,
        stage: str | None = None,
        initiator: str | None = None,
        run_number: int | None = None,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> dict[str, Any]:
        is_sa, can_conf = await self._require_admin_role()
        max_open = get_max_open_stage()
        auth_clause, params = await self._authorized_document_ids_sql(is_sa, can_conf)

        sv_rows = (
            await self.db.execute(
                text(f"""
                    SELECT d.document_id, d.name AS document_name, d.extension,
                           d.confidential, d.updated_at AS doc_updated_at,
                           sv.source_version_id, sv.revision, sv.target_stage AS upload_target_stage,
                           sv.created_at AS uploaded_at, sv.created_by AS uploaded_by
                      FROM v5_documents d
                      JOIN v5_document_source_versions sv ON sv.document_id = d.document_id
                     WHERE {auth_clause} AND sv.state = 'active'
                     ORDER BY sv.created_at DESC, d.document_id
                """),
                params,
            )
        ).mappings().all()

        if not sv_rows:
            return {
                "items": [],
                "total": 0,
                "stats": {"pending_start": 0, "queued": 0, "running": 0, "failed": 0, "succeeded": 0},
                "processing_defaults": await flow.public_defaults(self.db),
                "maximum_open_stage": max_open.value,
            }

        sv_ids = [row["source_version_id"] for row in sv_rows]
        job_rows = (
            await self.db.execute(
                text("""
                    SELECT job_id, document_id, source_version_id, run_number, run_kind,
                           parent_job_id, start_stage, target_stage, force_rebuild,
                           state, last_error, requested_by, attempt_count,
                           cancellation_requested_at, created_at, started_at, finished_at
                      FROM v5_document_update_jobs
                     WHERE source_version_id = ANY(:sv_ids)
                     ORDER BY run_number DESC, created_at DESC
                """),
                {"sv_ids": sv_ids},
            )
        ).mappings().all()

        jobs_by_sv: dict[UUID, list[dict[str, Any]]] = {}
        latest_ai: dict[UUID, dict[str, Any]] = {}
        run_num_by_id: dict[UUID, int] = {}
        actor_ids: set[UUID] = set()
        for row in sv_rows:
            if isinstance(row["uploaded_by"], UUID):
                actor_ids.add(row["uploaded_by"])
        for job in job_rows:
            j = dict(job)
            jobs_by_sv.setdefault(j["source_version_id"], []).append(j)
            if j["run_kind"] == "document_ai":
                latest_ai.setdefault(j["source_version_id"], j)
            run_num_by_id[j["job_id"]] = int(j["run_number"])
            if isinstance(j["requested_by"], UUID):
                actor_ids.add(j["requested_by"])

        latest_processing = {
            sv: next((j for j in jobs if j["run_kind"] != "document_ai"), None)
            for sv, jobs in jobs_by_sv.items()
        }
        latest_job_ids = [j["job_id"] for j in latest_processing.values() if j]
        latest_job_ids.extend(j["job_id"] for j in latest_ai.values())
        stages_by_job = await self._load_stages_for_jobs(latest_job_ids)
        details_by_job = await self._load_entry_details(latest_job_ids)
        actors = await resolve_actor_map(self.db, actor_ids)

        publish_cache: dict[UUID, bool] = {}
        context_kb_cache: dict[UUID, UUID | None] = {}
        stats = {"pending_start": 0, "queued": 0, "running": 0, "failed": 0, "succeeded": 0}
        all_chains: list[dict[str, Any]] = []

        for row in sv_rows:
            doc_id = row["document_id"]
            if doc_id not in publish_cache:
                publish_cache[doc_id] = await self.access.can_manage_all_active_kbs(doc_id)
                context_kb_cache[doc_id] = None if is_sa else await self.access.first_manageable_kb_id(doc_id)

            sv_id = row["source_version_id"]
            sv_jobs = jobs_by_sv.get(sv_id, [])
            has_active = any(j["state"] in ("queued", "running") and j["run_kind"] != "document_ai" for j in sv_jobs)

            def serialize_latest(latest_job):
                if not latest_job:
                    return None
                return self._serialize_run(
                    latest_job,
                    row["uploaded_at"],
                    stages_by_job.get(latest_job["job_id"], {}),
                    actors,
                    is_latest=True,
                    parent_run_number=run_num_by_id.get(latest_job["parent_job_id"]) if latest_job["parent_job_id"] else None,
                    entry_details=details_by_job.get(latest_job["job_id"]),
                )

            # Preserve publication status and normal pipeline controls in the
            # default list, even when a newer AI job fails or is cancelled.
            ai_run = serialize_latest(latest_ai.get(sv_id))
            if stage == "DOCUMENT_AI" and not ai_run:
                continue
            latest_run_view = ai_run if stage == "DOCUMENT_AI" else serialize_latest(latest_processing.get(sv_id))
            flags = self._compute_chain_flags(
                latest_run=latest_run_view,
                entry_details=details_by_job.get(latest_run_view["run_id"]) if latest_run_view else None,
                has_active_run=has_active,
                upload_target_stage=row["upload_target_stage"],
                can_publish=publish_cache[doc_id],
                max_open=max_open,
            )
            st = flags["status"]
            if st in stats:
                stats[st] += 1

            uploader = actors.get(row["uploaded_by"]) if isinstance(row["uploaded_by"], UUID) else None
            latest_initiator = latest_run_view["initiator"] if latest_run_view else uploader
            updated_at = (
                (latest_run_view["finished_at"] or latest_run_view["started_at"] or latest_run_view["created_at"])
                if latest_run_view
                else row["uploaded_at"]
            )
            all_chains.append({
                "chain_key": f"{doc_id}:{row['source_version_id']}",
                "document_id": doc_id,
                "document_code": document_business_code(doc_id),
                "document_name": row["document_name"],
                "extension": row["extension"],
                "confidential": bool(row["confidential"]),
                "source_version_id": row["source_version_id"],
                "source_revision": int(row["revision"]),
                "source_version_label": f"V{row['revision']}",
                "upload_target_stage": row["upload_target_stage"],
                "run_count": len(sv_jobs),
                "latest_run": latest_run_view,
                "latest_ai_run": ai_run,
                "latest_initiator": latest_initiator,
                "updated_at": updated_at,
                "uploaded_at": row["uploaded_at"],
                "context_kb_id": context_kb_cache[doc_id],
                **flags,
            })

        # Apply query filters
        filtered = all_chains
        if q:
            needle = q.strip().lower()
            filtered = [
                c for c in filtered
                if needle in c["document_name"].lower()
                or needle in c["document_code"].lower()
                or (c["latest_run"] and needle in c["latest_run"]["run_label"].lower())
            ]
        if status:
            filtered = [c for c in filtered if c["status"] == status]
        if stage:
            stage_names = _stage_filter_names(stage)
            filtered = [
                c for c in filtered
                if c["current_stage"] in stage_names or c["target_stage"] in stage_names
            ]
        if initiator:
            needle = initiator.strip().lower()
            filtered = [
                c for c in filtered
                if c["latest_initiator"] and (
                    needle in (c["latest_initiator"].get("actor_name") or "").lower()
                    or needle in (c["latest_initiator"].get("actor_employee_id") or "").lower()
                )
            ]
        if run_number is not None:
            filtered = [
                c for c in filtered
                if any(j["run_number"] == run_number for j in jobs_by_sv.get(c["source_version_id"], []))
            ]
        if date_from is not None:
            filtered = [c for c in filtered if c["updated_at"] >= date_from]
        if date_to is not None:
            filtered = [c for c in filtered if c["updated_at"] <= date_to]

        filtered.sort(key=lambda c: c["updated_at"], reverse=True)
        total = len(filtered)
        return {
            "items": filtered[offset: offset + limit],
            "total": total,
            "stats": stats,
            "processing_defaults": await flow.public_defaults(self.db),
            "maximum_open_stage": max_open.value,
        }

    async def _require_chain_access(self, document_id: UUID, source_version_id: UUID, *, lock: bool = False) -> tuple[dict[str, Any], bool]:
        is_sa, can_conf = await self._require_admin_role()
        auth_clause, params = await self._authorized_document_ids_sql(is_sa, can_conf)
        params.update(doc=document_id, sv=source_version_id)
        if lock:
            await self.db.execute(
                text("SELECT source_version_id FROM v5_document_source_versions WHERE source_version_id=:sv FOR UPDATE"),
                {"sv": source_version_id},
            )
        row = (
            await self.db.execute(
                text(f"""
                    SELECT d.document_id, d.processing_doc_id, d.name AS document_name,
                           d.extension, d.confidential, d.current_source_version_id,
                           sv.source_version_id, sv.revision, sv.target_stage AS upload_target_stage,
                           sv.created_at AS uploaded_at, sv.created_by AS uploaded_by
                      FROM v5_documents d
                      JOIN v5_document_source_versions sv ON sv.document_id = d.document_id
                     WHERE d.document_id = :doc AND sv.source_version_id = :sv
                       AND sv.state = 'active' AND {auth_clause}
                """),
                params,
            )
        ).mappings().one_or_none()
        if row is None:
            raise TaskNotFound(f"{document_id}:{source_version_id}")
        return dict(row), is_sa

    async def _require_run_access(self, run_id: UUID, *, lock: bool = False) -> tuple[dict[str, Any], dict[str, Any], bool]:
        is_sa, can_conf = await self._require_admin_role()
        auth_clause, params = await self._authorized_document_ids_sql(is_sa, can_conf)
        params["job"] = run_id
        if lock:
            await self.db.execute(
                text("SELECT job_id FROM v5_document_update_jobs WHERE job_id=:job FOR UPDATE"),
                {"job": run_id},
            )
        row = (
            await self.db.execute(
                text(f"""
                    SELECT j.job_id, j.document_id, j.source_version_id, j.entry_id,
                           j.run_number, j.run_kind, j.parent_job_id, j.start_stage,
                           j.target_stage, j.force_rebuild, j.state, j.last_error,
                           j.requested_by, j.attempt_count, j.cancellation_requested_at,
                           j.created_at, j.started_at, j.finished_at, j.missing,
                           d.processing_doc_id, d.name AS document_name, d.extension,
                           d.confidential, sv.revision, sv.target_stage AS upload_target_stage,
                           sv.created_at AS uploaded_at, sv.created_by AS uploaded_by
                      FROM v5_document_update_jobs j
                      JOIN v5_documents d ON d.document_id = j.document_id
                      JOIN v5_document_source_versions sv ON sv.source_version_id = j.source_version_id
                     WHERE j.job_id = :job AND {auth_clause}
                """),
                params,
            )
        ).mappings().one_or_none()
        if row is None:
            raise TaskNotFound(run_id)
        data = dict(row)
        chain_row = {
            "document_id": data["document_id"],
            "processing_doc_id": data["processing_doc_id"],
            "document_name": data["document_name"],
            "extension": data["extension"],
            "confidential": data["confidential"],
            "source_version_id": data["source_version_id"],
            "revision": data["revision"],
            "upload_target_stage": data["upload_target_stage"],
            "uploaded_at": data["uploaded_at"],
            "uploaded_by": data["uploaded_by"],
        }
        return data, chain_row, is_sa

    async def get_chain_detail(self, document_id: UUID, source_version_id: UUID) -> dict[str, Any]:
        row, is_sa = await self._require_chain_access(document_id, source_version_id)
        max_open = get_max_open_stage()
        job_rows = (
            await self.db.execute(
                text("""
                    SELECT job_id, document_id, source_version_id, run_number, run_kind,
                           parent_job_id, start_stage, target_stage, force_rebuild,
                           state, last_error, requested_by, attempt_count,
                           cancellation_requested_at, created_at, started_at, finished_at
                      FROM v5_document_update_jobs
                     WHERE document_id = :doc AND source_version_id = :sv
                     ORDER BY run_number DESC, created_at DESC
                """),
                {"doc": document_id, "sv": source_version_id},
            )
        ).mappings().all()
        jobs = [dict(j) for j in job_rows]
        run_num_by_id = {j["job_id"]: int(j["run_number"]) for j in jobs}
        actor_ids = {j["requested_by"] for j in jobs if isinstance(j["requested_by"], UUID)}
        if isinstance(row["uploaded_by"], UUID):
            actor_ids.add(row["uploaded_by"])
        stages_by_job = await self._load_stages_for_jobs([j["job_id"] for j in jobs])
        details_by_job = await self._load_entry_details([j["job_id"] for j in jobs])
        actors = await resolve_actor_map(self.db, actor_ids)

        latest_by_kind = {}
        for j in jobs:
            latest_by_kind.setdefault(j["run_kind"] == "document_ai", j["job_id"])
        run_views = [
            self._serialize_run(
                j, row["uploaded_at"], stages_by_job.get(j["job_id"], {}), actors,
                is_latest=j["job_id"] in latest_by_kind.values(),
                parent_run_number=run_num_by_id.get(j["parent_job_id"]) if j["parent_job_id"] else None,
                entry_details=details_by_job.get(j["job_id"]),
            )
            for j in jobs
        ]
        can_publish = await self.access.can_manage_all_active_kbs(document_id)
        context_kb_id = None if is_sa else await self.access.first_manageable_kb_id(document_id)
        latest = next((r for r in run_views if r["run_kind"] != "document_ai"), None)
        ai_run = next((r for r in run_views if r["run_kind"] == "document_ai"), None)
        has_active = any(r["state"] in ("queued", "running") and r["run_kind"] != "document_ai" for r in run_views)
        flags = self._compute_chain_flags(
            latest_run=latest,
            entry_details=details_by_job.get(latest["run_id"]) if latest else None,
            has_active_run=has_active,
            upload_target_stage=row["upload_target_stage"],
            can_publish=can_publish,
            max_open=max_open,
        )
        uploader = actors.get(row["uploaded_by"]) if isinstance(row["uploaded_by"], UUID) else None
        updated_at = (latest["finished_at"] or latest["started_at"] or latest["created_at"]) if latest else row["uploaded_at"]
        chain_view = {
            "chain_key": f"{document_id}:{source_version_id}",
            "document_id": document_id,
            "document_code": document_business_code(document_id),
            "document_name": row["document_name"],
            "extension": row["extension"],
            "confidential": bool(row["confidential"]),
            "source_version_id": source_version_id,
            "source_revision": int(row["revision"]),
            "source_version_label": f"V{row['revision']}",
            "upload_target_stage": row["upload_target_stage"],
            "run_count": len(run_views),
            "latest_run": latest,
            "latest_ai_run": ai_run,
            "latest_initiator": latest["initiator"] if latest else uploader,
            "updated_at": updated_at,
            "uploaded_at": row["uploaded_at"],
            "context_kb_id": context_kb_id,
            **flags,
        }
        return {"chain": chain_view, "runs": run_views, "maximum_open_stage": max_open.value}

    async def get_run_detail(self, run_id: UUID) -> dict[str, Any]:
        job, chain_row, is_sa = await self._require_run_access(run_id)
        max_open = get_max_open_stage()
        latest_id = await self.db.scalar(
            text("""
                SELECT job_id FROM v5_document_update_jobs
                 WHERE document_id=:doc AND source_version_id=:sv
                   AND (run_kind='document_ai')=:ai
                 ORDER BY run_number DESC, created_at DESC LIMIT 1
            """),
            {"doc": job["document_id"], "sv": job["source_version_id"], "ai": job["run_kind"] == "document_ai"},
        )
        has_active = bool(await self.db.scalar(
            text("""
                SELECT EXISTS(
                  SELECT 1 FROM v5_document_update_jobs
                   WHERE document_id=:doc AND source_version_id=:sv
                     AND run_kind<>'document_ai'
                     AND state IN ('queued','running')
                )
            """),
            {"doc": job["document_id"], "sv": job["source_version_id"]},
        ))
        parent_num = None
        if job["parent_job_id"]:
            parent_num = await self.db.scalar(
                text("SELECT run_number FROM v5_document_update_jobs WHERE job_id=:pid"),
                {"pid": job["parent_job_id"]},
            )
        stages_by_job = await self._load_stages_for_jobs([run_id])
        details_by_job = await self._load_entry_details([run_id])
        actor_ids = {job["requested_by"]} if isinstance(job["requested_by"], UUID) else set()
        actors = await resolve_actor_map(self.db, actor_ids)
        run_view = self._serialize_run(
            job, chain_row["uploaded_at"], stages_by_job.get(run_id, {}), actors,
            is_latest=(latest_id == run_id), parent_run_number=parent_num,
            entry_details=details_by_job.get(run_id),
        )
        can_publish = await self.access.can_manage_all_active_kbs(job["document_id"])
        context_kb_id = None if is_sa else await self.access.first_manageable_kb_id(job["document_id"])
        flags = self._compute_chain_flags(
            latest_run=run_view,
            entry_details=details_by_job.get(run_view["run_id"]) if run_view else None,
            has_active_run=has_active,
            upload_target_stage=chain_row["upload_target_stage"],
            can_publish=can_publish,
            max_open=max_open,
        )
        return {
            "run": run_view,
            "document_id": job["document_id"],
            "document_code": document_business_code(job["document_id"]),
            "document_name": chain_row["document_name"],
            "extension": chain_row["extension"],
            "confidential": bool(chain_row["confidential"]),
            "source_version_id": job["source_version_id"],
            "source_revision": int(chain_row["revision"]),
            "source_version_label": f"V{chain_row['revision']}",
            "upload_target_stage": chain_row["upload_target_stage"],
            "context_kb_id": context_kb_id,
            "can_continue": flags["can_continue"],
            "can_retry": flags["can_retry"],
            "can_cancel": flags["can_cancel"],
            "can_reprocess": flags["can_reprocess"],
            "can_publish": flags["can_publish"],
            "maximum_open_stage": max_open.value,
        }

    async def get_run_stages(self, run_id: UUID) -> list[dict[str, Any]]:
        job, chain_row, _ = await self._require_run_access(run_id)
        stages_by_job = await self._load_stages_for_jobs([run_id])
        return _build_stage_segments(chain_row["uploaded_at"], job["target_stage"], stages_by_job.get(run_id, {}))

    async def get_run_attempts(self, run_id: UUID) -> list[dict[str, Any]]:
        await self._require_run_access(run_id)
        rows = (
            await self.db.execute(
                text("""
                    SELECT attempt_row_id, job_id, stage, attempt_number, state,
                           reused, reused_from_job_id, artifact_ids,
                           error_code, error_message, started_at, finished_at, duration_ms
                      FROM v5_document_run_attempts
                     WHERE job_id = :job
                     ORDER BY started_at DESC, attempt_number DESC
                """),
                {"job": run_id},
            )
        ).mappings().all()
        return [
            {
                "attempt_id": r["attempt_row_id"],
                "run_id": r["job_id"],
                "stage": r["stage"],
                "attempt_number": int(r["attempt_number"]),
                "state": r["state"],
                "reused": bool(r["reused"]),
                "reused_from_job_id": r["reused_from_job_id"],
                "artifact_ids": r["artifact_ids"] if isinstance(r["artifact_ids"], list) else [],
                "error_code": r["error_code"],
                "error_message": r["error_message"],
                "started_at": r["started_at"],
                "finished_at": r["finished_at"],
                "duration_ms": r["duration_ms"],
                "executor_label": executor_label("worker"),
            }
            for r in rows
        ]

    async def get_run_events(self, run_id: UUID) -> list[dict[str, Any]]:
        job, chain_row, _ = await self._require_run_access(run_id)
        rows = (
            await self.db.execute(
                text("""
                    SELECT event_id, document_id, source_version_id, job_id, run_number,
                           stage, attempt_number, event_type, state, actor_id, executor_type,
                           duration_ms, error_code, error_message, detail, created_at
                      FROM v5_document_processing_events
                     WHERE job_id = :job
                     ORDER BY created_at DESC, event_id DESC
                """),
                {"job": run_id},
            )
        ).mappings().all()
        actor_ids = {r["actor_id"] for r in rows if isinstance(r["actor_id"], UUID)}
        actors = await resolve_actor_map(self.db, actor_ids)
        return [
            {
                "event_id": str(r["event_id"]),
                "document_id": r["document_id"],
                "source_version_id": r["source_version_id"],
                "run_id": r["job_id"],
                "run_number": r["run_number"],
                "stage": r["stage"],
                "attempt_number": r["attempt_number"],
                "event_type": r["event_type"],
                "state": r["state"],
                "initiator": (
                    {"actor_type": "system", "actor_name": "系统", "actor_employee_id": None}
                    if r["actor_id"] is None
                    else actors.get(r["actor_id"], {"actor_type": "unknown", "actor_name": "未知账号", "actor_employee_id": None})
                ),
                "executor_type": r["executor_type"],
                "executor_label": executor_label(r["executor_type"]),
                "duration_ms": r["duration_ms"],
                "error_code": r["error_code"],
                "error_message": r["error_message"],
                "detail": r["detail"] if isinstance(r["detail"], dict) else {},
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    async def get_run_artifacts(self, run_id: UUID) -> list[dict[str, Any]]:
        job, _, is_sa = await self._require_run_access(run_id)
        stage_rows = (
            await self.db.execute(
                text("""
                    SELECT stage, state, reused, reused_from_run_number, artifact_ids, detail, finished_at
                      FROM v5_document_run_stages
                     WHERE job_id = :job
                """),
                {"job": run_id},
            )
        ).mappings().all()
        artifacts: list[dict[str, Any]] = []
        stage_map = {r["stage"]: dict(r) for r in stage_rows}

        def _short(val: Any) -> str:
            s = str(val).replace("-", "")
            return s[:8].upper()

        type_for_stage = {
            "MARKDOWN": ("markdown", "MD"),
            "CHUNK": ("chunk_build", "CB"),
            "EMBEDDING": ("embedding", "EMB"),
            "MILVUS": ("milvus_resource", "VEC"),
            "PUBLISHED": ("index_version", "IDX"),
        }
        for st_name, (atype, prefix) in type_for_stage.items():
            row = stage_map.get(st_name)
            if not row:
                continue
            ids = row["artifact_ids"] if isinstance(row["artifact_ids"], list) else []
            detail = row["detail"] if isinstance(row["detail"], dict) else {}
            for idx, aid in enumerate(ids):
                meta = {}
                if st_name == "MARKDOWN" and detail.get("markdown_kind"):
                    meta["kind"] = detail["markdown_kind"]
                elif st_name == "CHUNK" and detail.get("chunk_counts"):
                    counts = detail["chunk_counts"]
                    if isinstance(counts, dict) and str(aid) in counts:
                        meta["chunk_count"] = counts[str(aid)]
                elif st_name == "EMBEDDING" and detail.get("embedding_meta"):
                    em = detail["embedding_meta"]
                    if isinstance(em, dict) and str(aid) in em:
                        meta.update(em[str(aid)])
                elif st_name == "PUBLISHED" and is_sa and detail.get("published_kbs"):
                    meta["kb_count"] = len(detail["published_kbs"])
                artifacts.append({
                    "artifact_type": atype,
                    "artifact_id": str(aid),
                    "label": f"{prefix}-{_short(aid)}" + (f" (#{idx + 1})" if len(ids) > 1 else ""),
                    "stage": st_name,
                    "state": "reused" if row["reused"] else row["state"],
                    "reused": bool(row["reused"]),
                    "reused_from_run_number": row["reused_from_run_number"],
                    "created_at": row["finished_at"],
                    "metadata": meta,
                })
        return artifacts

    async def _create_run_record(
        self,
        *,
        chain_row: dict[str, Any],
        run_kind: str,
        parent_job_id: UUID | None,
        start_stage: DocumentStage,
        target_stage: DocumentStage,
        force_rebuild: bool,
        is_sa: bool,
        analyze_images: bool | None = None,
        caption_options: CaptionOptions | None = None,
        chunkers: list[chunking.Selection] | None = None,
        extra_details: dict[str, Any] | None = None,
        inherited_caption: dict[str, Any] | None = None,
        frozen_embeddings: list[Any] | None = None,
    ) -> dict[str, Any]:
        require_open_stage(target_stage)
        if stage_index(start_stage) > stage_index(target_stage):
            raise TaskValidationError("start_stage must not exceed target_stage")
        if target_stage == DocumentStage.PUBLISHED:
            if not await self.access.can_manage_all_active_kbs(chain_row["document_id"]):
                raise TaskAccessDenied("PUBLISH_PERMISSION_INSUFFICIENT")

        doc_id = chain_row["document_id"]
        sv_id = chain_row["source_version_id"]
        has_active = bool(await self.db.scalar(
            text("""
                SELECT EXISTS(
                  SELECT 1 FROM v5_document_update_jobs
                   WHERE document_id=:doc AND source_version_id=:sv
                     AND run_kind<>'document_ai'
                     AND state IN ('queued','running')
                )
            """),
            {"doc": doc_id, "sv": sv_id},
        ))
        if has_active:
            raise TaskConflict("ACTIVE_RUN_ALREADY_EXISTS")

        run_number = await _next_run_number(self.db, doc_id, sv_id)
        job_id = uuid4()

        from dataclasses import asdict
        from app.services.document_management import resolve_run_embeddings

        if frozen_embeddings is not None:
            computation_snapshot = [asdict(item) for item in frozen_embeddings]
        else:
            computation_snapshot = [
                asdict(item) for item in await resolve_run_embeddings(self.db)
            ]
        images = analyze_images is not False or target_stage == DocumentStage.VLM_CAPTION
        # Capture an explicit system binding before the job enters the queue.
        # A retry continues to use the same capability row.
        if images and not (extra_details or {}).get("vlm_model_id"):
            caption = await self.db.scalar(text(
                "SELECT vlm_caption_model_id FROM system_default_models WHERE singleton"
            ))
            if caption:
                extra_details = {**(extra_details or {}), "vlm_model_id": str(caption)}
        from app.services.structure_bundle import accepted_rules
        details_payload = {
            "analyze_images": images,
            "run_number": run_number,
            "run_kind": run_kind,
            "start_stage": start_stage.value,
            "target_stage": target_stage.value,
            "force_rebuild": force_rebuild,
            "embedding_snapshot": computation_snapshot,
            **(extra_details or {}),
            "document_rules": await accepted_rules(
                self.db, None if (extra_details or {}).get("purpose") == "embedding_refresh"
                else chain_row.get("extension"),
                refresh=(extra_details or {}).get("purpose") == "embedding_refresh",
                caption=caption_options, inherited_caption=inherited_caption,
            ),
        }
        if (stage_index(target_stage) >= stage_index(DocumentStage.CHUNK)
                and details_payload.get("purpose") != "embedding_refresh"):
            _, settings = await chunking.load(self.db)
            details_payload["chunk_snapshot"] = chunking.accept(settings, chunkers)
        elif chunkers is not None:
            raise TaskValidationError("CHUNK_STAGE_REQUIRED")
        job = await _insert_run(
            self.db, doc_id=doc_id, sv_id=sv_id, job_id=job_id, actor_id=self.api.owner,
            run_number=run_number, run_kind=run_kind, start_stage=start_stage.value,
            target_stage=target_stage.value, details_payload=details_payload,
            parent_job_id=parent_job_id, force_rebuild=force_rebuild,
        )

        await initialize_run_stages(
            self.db,
            job_id=job_id,
            document_id=doc_id,
            source_version_id=sv_id,
            target_stage=target_stage,
            start_stage=start_stage,
            skip_images=not images,
            skip_before_start=(extra_details or {}).get("purpose") == "embedding_refresh",
        )
        await record_processing_event(
            self.db,
            document_id=doc_id,
            source_version_id=sv_id,
            job_id=job_id,
            run_number=run_number,
            stage=start_stage.value,
            event_type="run.created",
            state="queued",
            actor_id=self.api.owner,
            executor_type="user",
            detail={
                "run_kind": run_kind,
                "start_stage": start_stage.value,
                "target_stage": target_stage.value,
                "force_rebuild": force_rebuild,
                "parent_run_id": str(parent_job_id) if parent_job_id else None,
                "purpose": (extra_details or {}).get("purpose"),
            },
        )
        stages_by_job = await self._load_stages_for_jobs([job_id])
        actors = await resolve_actor_map(self.db, {self.api.owner})
        parent_num = None
        if parent_job_id:
            parent_num = await self.db.scalar(
                text("SELECT run_number FROM v5_document_update_jobs WHERE job_id=:pid"),
                {"pid": parent_job_id},
            )
        return self._serialize_run(
            dict(job), chain_row["uploaded_at"], stages_by_job.get(job_id, {}), actors,
            is_latest=True, parent_run_number=parent_num,
            entry_details=details_payload,
        )

    async def start_run(
        self,
        document_id: UUID,
        source_version_id: UUID,
        *,
        target_stage: str | None = None,
        start_stage: DocumentStage = DocumentStage.MARKDOWN,
        run_kind: str = "start",
        force_rebuild: bool = False,
        analyze_images: bool | None = None,
        caption_options: CaptionOptions | None = None,
        chunkers: list[chunking.Selection] | None = None,
        extra_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        chain_row, is_sa = await self._require_chain_access(document_id, source_version_id, lock=True)
        policy = await flow.defaults(self.db) if target_stage is None or analyze_images is None else None
        if target_stage:
            target = DocumentStage(target_stage)
        elif policy and policy.target_stage != "UPLOAD":
            target = DocumentStage(policy.target_stage)
        elif chain_row["upload_target_stage"] != "UPLOAD":
            target = DocumentStage(chain_row["upload_target_stage"])
        else:
            target = get_max_open_stage()
            if target == DocumentStage.UPLOAD:
                require_open_stage(DocumentStage.MARKDOWN)
        target = complete_vector_target(target)
        if target == DocumentStage.UPLOAD:
            raise TaskValidationError("target_stage must be beyond UPLOAD")
        run_view = await self._create_run_record(
            chunkers=chunkers, caption_options=caption_options,
            analyze_images=analyze_images if analyze_images is not None else (policy.analyze_images if policy else True),
            chain_row=chain_row,
            run_kind=run_kind,
            parent_job_id=None,
            start_stage=start_stage,
            target_stage=target,
            force_rebuild=force_rebuild,
            is_sa=is_sa,
            extra_details=extra_details,
        )
        return {"run": run_view, "action": run_kind}

    async def continue_run(self, run_id: UUID, *, target_stage: str | None = None,
                           analyze_images: bool | None = None,
                           caption_options: CaptionOptions | None = None,
                           chunkers: list[chunking.Selection] | None = None) -> dict[str, Any]:
        parent_job, chain_row, is_sa = await self._require_run_access(run_id, lock=True)
        if parent_job["run_kind"] == "document_ai":
            raise TaskConflict("USE_DOCUMENT_AI_GENERATION")
        await self.db.execute(
            text("SELECT source_version_id FROM v5_document_source_versions WHERE source_version_id=:sv FOR UPDATE"),
            {"sv": parent_job["source_version_id"]},
        )
        if parent_job["state"] not in ("succeeded",):
            raise TaskConflict("ONLY_SUCCEEDED_RUN_CAN_CONTINUE")
        from app.services.structure_bundle import continued_caption
        parent = (await self._load_entry_details([run_id])).get(run_id, {})
        try:
            inherited_caption = continued_caption(parent.get("document_rules", {}), caption_options)
        except ValueError:
            raise TaskConflict("OBSOLETE_PROCESSING_RULES_REPROCESS_REQUIRED") from None
        stages_by_job = await self._load_stages_for_jobs([run_id])
        parent_stages = stages_by_job.get(run_id, {})
        first_unmet = DocumentStage.MARKDOWN
        for st in EXECUTABLE_STAGES:
            row = parent_stages.get(st.value)
            if row and (row["state"] in ("succeeded", "reused") or (st == DocumentStage.VLM_CAPTION and row["state"] == "skipped")):
                continue
            first_unmet = st
            break
        else:
            raise TaskConflict("RUN_ALREADY_AT_FINAL_STAGE")

        policy = await flow.defaults(self.db)
        target = complete_vector_target(
            DocumentStage(target_stage) if target_stage else flow.run_target(policy, get_max_open_stage(), first_unmet)
        )
        if stage_index(target) < stage_index(first_unmet):
            raise TaskValidationError("target_stage must be at or beyond the first unmet stage")
        run_view = await self._create_run_record(
            chunkers=chunkers, inherited_caption=inherited_caption,
            analyze_images=analyze_images if analyze_images is not None else (policy.analyze_images if policy else True),
            chain_row=chain_row,
            run_kind="continue",
            extra_details={"vlm_model_id": parent["vlm_model_id"]} if parent.get("vlm_model_id") else None,
            parent_job_id=run_id,
            start_stage=first_unmet,
            target_stage=target,
            force_rebuild=False,
            is_sa=is_sa,
        )
        return {"run": run_view, "action": "continue"}

    async def reprocess_run(
        self, run_id: UUID, *, start_stage: str = "MARKDOWN", target_stage: str | None = None,
        analyze_images: bool | None = None,
        caption_options: CaptionOptions | None = None,
        chunkers: list[chunking.Selection] | None = None,
    ) -> dict[str, Any]:
        parent_job, chain_row, is_sa = await self._require_run_access(run_id, lock=True)
        if parent_job["run_kind"] == "document_ai":
            raise TaskConflict("USE_DOCUMENT_AI_GENERATION")
        await self.db.execute(
            text("SELECT source_version_id FROM v5_document_source_versions WHERE source_version_id=:sv FOR UPDATE"),
            {"sv": parent_job["source_version_id"]},
        )
        if parent_job["state"] in ("queued", "running"):
            raise TaskConflict("CANNOT_REPROCESS_ACTIVE_RUN")
        policy = await flow.defaults(self.db)
        start = DocumentStage(start_stage)
        target = complete_vector_target(
            DocumentStage(target_stage) if target_stage else flow.run_target(policy, DocumentStage(parent_job["target_stage"]), start)
        )
        run_view = await self._create_run_record(
            chunkers=chunkers, caption_options=caption_options,
            analyze_images=analyze_images if analyze_images is not None else (policy.analyze_images if policy else True),
            chain_row=chain_row,
            run_kind="reprocess",
            parent_job_id=run_id,
            start_stage=start,
            target_stage=target,
            force_rebuild=True,
            is_sa=is_sa,
        )
        return {"run": run_view, "action": "reprocess"}

    async def retry_run(self, run_id: UUID) -> dict[str, Any]:
        """Retry a failed Run in-place: same Run ID & run_number, preserves prior attempts."""
        job, chain_row, _ = await self._require_run_access(run_id, lock=True)
        if job["run_kind"] == "document_ai":
            raise TaskConflict("USE_DOCUMENT_AI_GENERATION")
        if job["state"] != "failed":
            raise TaskConflict("ONLY_FAILED_RUN_CAN_RETRY")
        target = complete_vector_target(DocumentStage(job["target_stage"]))
        require_open_stage(target)
        if target == DocumentStage.PUBLISHED:
            if not await self.access.can_manage_all_active_kbs(job["document_id"]):
                raise TaskAccessDenied("PUBLISH_PERMISSION_INSUFFICIENT")

        from app.services.structure_bundle import require_native_job
        details = (await self._load_entry_details([run_id])).get(run_id)
        try:
            require_native_job(details, before_chunk=stage_index(target) < stage_index(DocumentStage.CHUNK))
        except ValueError:
            raise TaskConflict("OBSOLETE_PROCESSING_RULES_REPROCESS_REQUIRED") from None

        # Keep succeeded/reused stages intact; reset only failed/cancelled stages back to queued/pending
        await self.db.execute(
            text("""
                UPDATE v5_document_run_stages
                   SET state = CASE WHEN state = 'failed' THEN 'queued' ELSE 'pending' END,
                       error_code = NULL, error_message = NULL,
                       finished_at = NULL, duration_ms = NULL,
                       updated_at = clock_timestamp()
                 WHERE job_id = :job AND state IN ('failed', 'cancelled')
            """),
            {"job": run_id},
        )
        updated = (
            await self.db.execute(
                text("""
                    UPDATE v5_document_update_jobs
                       SET state = 'queued', last_error = NULL,
                           lease_token = NULL, lease_expires_at = NULL,
                           finished_at = NULL, cancellation_requested_at = NULL,
                           cancellation_requested_by = NULL,
                           target_stage = :target_stage
                     WHERE job_id = :job
                    RETURNING job_id, document_id, source_version_id, run_number, run_kind,
                              parent_job_id, start_stage, target_stage, force_rebuild,
                              state, last_error, requested_by, attempt_count,
                              cancellation_requested_at, created_at, started_at, finished_at
                """),
                {"job": run_id, "target_stage": target.value},
            )
        ).mappings().one()
        await self.db.execute(
            text("""
                UPDATE v5_document_processing_entries
                   SET state = 'queued', updated_at = clock_timestamp()
                 WHERE entry_id = :entry
            """),
            {"entry": job["entry_id"]},
        )
        await record_processing_event(
            self.db,
            document_id=job["document_id"],
            source_version_id=job["source_version_id"],
            job_id=run_id,
            run_number=int(job["run_number"]),
            event_type="run.retried",
            state="queued",
            actor_id=self.api.owner,
            executor_type="user",
            detail={"target_stage": job["target_stage"]},
        )
        stages_by_job = await self._load_stages_for_jobs([run_id])
        details_by_job = await self._load_entry_details([run_id])
        actors = await resolve_actor_map(self.db, {updated["requested_by"]})
        parent_num = None
        if updated["parent_job_id"]:
            parent_num = await self.db.scalar(
                text("SELECT run_number FROM v5_document_update_jobs WHERE job_id=:pid"),
                {"pid": updated["parent_job_id"]},
            )
        return {
            "run": self._serialize_run(
                dict(updated), chain_row["uploaded_at"], stages_by_job.get(run_id, {}), actors,
                is_latest=True, parent_run_number=parent_num,
                entry_details=details_by_job.get(run_id),
            ),
            "action": "retry",
        }

    async def cancel_run(self, run_id: UUID) -> dict[str, Any]:
        job, chain_row, _ = await self._require_run_access(run_id, lock=True)
        if job["state"] not in ("queued", "running"):
            raise TaskConflict("ONLY_ACTIVE_RUN_CAN_CANCEL")

        if job["state"] == "queued":
            updated = (
                await self.db.execute(
                    text("""
                        UPDATE v5_document_update_jobs
                           SET state = 'cancelled',
                               cancellation_requested_at = clock_timestamp(),
                               cancellation_requested_by = :actor,
                               finished_at = clock_timestamp(),
                               lease_token = NULL, lease_expires_at = NULL
                         WHERE job_id = :job AND state = 'queued'
                        RETURNING job_id, document_id, source_version_id, run_number, run_kind,
                                  parent_job_id, start_stage, target_stage, force_rebuild,
                                  state, last_error, requested_by, attempt_count,
                                  cancellation_requested_at, created_at, started_at, finished_at
                    """),
                    {"job": run_id, "actor": self.api.owner},
                )
            ).mappings().one()
            await self.db.execute(
                text("""
                    UPDATE v5_document_run_stages
                       SET state = 'cancelled', updated_at = clock_timestamp()
                     WHERE job_id = :job AND state IN ('pending', 'queued')
                """),
                {"job": run_id},
            )
            await self.db.execute(
                text("""
                    UPDATE v5_document_processing_entries
                       SET state = 'cancelled', updated_at = clock_timestamp()
                     WHERE entry_id = :entry
                """),
                {"entry": job["entry_id"]},
            )
            await record_processing_event(
                self.db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=run_id,
                run_number=int(job["run_number"]),
                event_type="run.cancelled",
                state="cancelled",
                actor_id=self.api.owner,
                executor_type="user",
                detail={"cancelled_while": "queued"},
            )
        else:
            updated = (
                await self.db.execute(
                    text("""
                        UPDATE v5_document_update_jobs
                           SET cancellation_requested_at = COALESCE(cancellation_requested_at, clock_timestamp()),
                               cancellation_requested_by = COALESCE(cancellation_requested_by, :actor)
                         WHERE job_id = :job
                        RETURNING job_id, document_id, source_version_id, run_number, run_kind,
                                  parent_job_id, start_stage, target_stage, force_rebuild,
                                  state, last_error, requested_by, attempt_count,
                                  cancellation_requested_at, created_at, started_at, finished_at
                    """),
                    {"job": run_id, "actor": self.api.owner},
                )
            ).mappings().one()
            await record_processing_event(
                self.db,
                document_id=job["document_id"],
                source_version_id=job["source_version_id"],
                job_id=run_id,
                run_number=int(job["run_number"]),
                event_type="run.cancellation_requested",
                state="running",
                actor_id=self.api.owner,
                executor_type="user",
                detail={"cancelled_while": "running"},
            )

        stages_by_job = await self._load_stages_for_jobs([run_id])
        details_by_job = await self._load_entry_details([run_id])
        actors = await resolve_actor_map(self.db, {updated["requested_by"]})
        parent_num = None
        if updated["parent_job_id"]:
            parent_num = await self.db.scalar(
                text("SELECT run_number FROM v5_document_update_jobs WHERE job_id=:pid"),
                {"pid": updated["parent_job_id"]},
            )
        return {
            "run": self._serialize_run(
                dict(updated), chain_row["uploaded_at"], stages_by_job.get(run_id, {}), actors,
                is_latest=True, parent_run_number=parent_num,
                entry_details=details_by_job.get(run_id),
            ),
            "action": "cancel",
        }
