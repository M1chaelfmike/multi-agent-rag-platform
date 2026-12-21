"""Reconcile persisted upload requests into the existing vector index queue."""
from uuid import UUID
from time import perf_counter

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.core.config import get_settings
from app.services.chunk_processor import chunk_config_from_settings
from app.services.chunk_repository import build_chunks_for_run
from app.services.kb_embedding import read_binding, rebuild_pending
from app.services.model_availability import ModelUnavailableError
from app.services.model_directory import DirectoryError, resolve_locked_model
from app.services.model_registry import ModelError, public_snapshot
from app.services.original_pdf_storage import make_minio_client
from app.services.vector_index_jobs import submit_index_locked


async def auto_index_schema_ready(conn) -> bool:
    return (await conn.execute(text("SELECT to_regclass('public.auto_index_requests') IS NOT NULL"))).scalar_one()


async def record_auto_index_requests(conn, kb_id: UUID, run_ids: tuple[UUID, ...]) -> None:
    await conn.execute(text("""
        INSERT INTO auto_index_requests (kb_id, run_id) VALUES (:kb, :run)
        ON CONFLICT (kb_id,run_id) DO NOTHING
    """), [{"kb": kb_id, "run": run_id} for run_id in run_ids])


async def set_request(conn, key, status: str, *, reason=None, job_id=None, phase=None,
                      retry_delay_seconds: int = 15) -> None:
    await conn.execute(text("""
        UPDATE auto_index_requests
        SET status=:status,reason=:reason,job_id=:job,phase=:phase,updated_at=now(),
            next_attempt_at=now()+CAST(:delay AS integer)*interval '1 second'
        WHERE kb_id=:kb AND run_id=:run
    """), {**key, "status": status, "reason": reason, "job": job_id, "phase": phase,
           "delay": int(retry_delay_seconds) if status == "waiting" else 0})


async def auto_index_once(db, settings) -> bool:
    async with db.engine.begin() as conn:
        if not await auto_index_schema_ready(conn):
            return False
        key = (await conn.execute(text("""
            SELECT a.kb_id AS kb, a.run_id AS run
            FROM auto_index_requests a
            JOIN processing_runs r ON r.id=a.run_id
            WHERE a.status IN ('pending','waiting') AND a.next_attempt_at <= now()
                AND r.status IN ('completed','cancelled')
            ORDER BY a.next_attempt_at,a.created_at,a.run_id LIMIT 1
        """))).mappings().one_or_none()
        if key is None:
            return False
        kb_status = (await conn.execute(text("""
            SELECT status FROM knowledge_bases WHERE id=:kb FOR UPDATE
        """), key)).scalar_one_or_none()
        if kb_status is None:
            return True
        request = (await conn.execute(text("""
            SELECT r.status AS processing_status,
                   EXISTS (SELECT 1 FROM knowledge_base_documents m
                           WHERE m.kb_id=a.kb_id AND m.document_id=r.document_id) AS member
            FROM auto_index_requests a JOIN processing_runs r ON r.id=a.run_id
            WHERE a.kb_id=:kb AND a.run_id=:run AND a.status IN ('pending','waiting')
              AND a.next_attempt_at <= now()
            FOR UPDATE OF a
        """), key)).mappings().one_or_none()
        if request is None:
            return True
        if request["processing_status"] == "cancelled" or not request["member"]:
            reason = "PROCESSING_CANCELLED" if request["processing_status"] == "cancelled" else "INDEX_MEMBERSHIP_CHANGED"
            await set_request(conn, key, "cancelled", reason=reason)
            return True
        if request["processing_status"] != "completed":
            return True
        wait_delay = int(getattr(settings, "WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS", 15))
        binding = await read_binding(conn, key["kb"])
        if kb_status != "active" or not binding or await rebuild_pending(conn, key["kb"]):
            reason = ("KNOWLEDGE_BASE_NOT_ACTIVE" if kb_status != "active" else
                      "KB_EMBEDDING_NOT_BOUND" if not binding else "KB_EMBEDDING_REBUILD_IN_PROGRESS")
            await set_request(conn, key, "waiting", reason=reason, retry_delay_seconds=wait_delay)
            return True
        try:
            await resolve_locked_model(conn, settings, binding, "embedding", lock=True, affected_operation="auto_index")
        except ModelUnavailableError as exc:
            from app.services.infrastructure_clients import active_infrastructure

            if active_infrastructure.get() is not None:
                await set_request(conn, key, "waiting", reason=exc.code, retry_delay_seconds=wait_delay)
                return True
            # Stop auto-retrying while the model/provider is disabled; user can manually retry after re-enable.
            await set_request(conn, key, "failed", reason=exc.code, phase="preflight")
            return True
        except ModelError as exc:
            await set_request(conn, key, "waiting", reason=str(exc), retry_delay_seconds=wait_delay)
            return True

        chunk_stage_failed = False
        chunk_ms = None

        async def build():
            nonlocal chunk_stage_failed, chunk_ms
            try:
                started = perf_counter()
                report = await build_chunks_for_run(db, run_id=key["run"], minio_client=make_minio_client(settings),
                                                     config=chunk_config_from_settings(settings), apply=True)
                chunk_ms = round((perf_counter() - started) * 1000, 2)
                return UUID(report["chunk_build_id"])
            except Exception:
                chunk_stage_failed = True
                raise

        try:
            async with conn.begin_nested():
                result = await submit_index_locked(
                    conn, settings, kb_id=key["kb"], run_id=key["run"],
                    snapshot=binding, replaces_scope_id=None, build_chunks=build,
                    affected_operation="auto_index",
                )
        except ModelUnavailableError as exc:
            await set_request(conn, key, "failed", reason=exc.code, phase="preflight")
        except DirectoryError as exc:
            await set_request(conn, key, "waiting", reason=str(exc), retry_delay_seconds=wait_delay)
        except Exception as exc:
            message = str(exc)
            reason = message[:100] if message.isupper() and message.replace("_", "").isalnum() else (
                "AUTO_INDEX_CHUNK_BUILD_FAILED" if chunk_stage_failed else "AUTO_INDEX_DISPATCH_FAILED")
            if reason in {"INDEX_OTHER_MODEL_JOB_PENDING", "KB_EMBEDDING_REBUILD_IN_PROGRESS",
                          "KB_EMBEDDING_REBUILD_REQUIRED", "INDEX_KB_MODEL_CONFLICT"}:
                await set_request(conn, key, "waiting", reason=reason, retry_delay_seconds=wait_delay)
            elif reason == "INDEX_RUN_NOT_COMPLETED_OR_OUTSIDE_KB":
                await set_request(conn, key, "cancelled", reason="INDEX_MEMBERSHIP_CHANGED")
            else:
                await set_request(conn, key, "failed", reason=reason, phase="chunks" if chunk_stage_failed else "dispatch")
        else:
            if result["result"] == "ALREADY_INDEXED":
                await set_request(conn, key, "ready", reason="ALREADY_INDEXED")
            else:
                if chunk_ms is not None and "timings_ms" in result["job"]:
                    await conn.execute(text("""
                        UPDATE vector_index_jobs SET timings_ms=:timings WHERE id=:id
                    """).bindparams(bindparam("timings", type_=JSONB())),
                        {"id": result["job"]["id"], "timings": {"chunk_build": chunk_ms}})
                await set_request(conn, key, "linked", job_id=result["job"]["id"])
    return True


_STATUS_QUERY = """
    SELECT a.kb_id, a.run_id, a.status, a.reason, a.phase, a.updated_at, a.job_id,
           r.status AS processing_status, j.status AS job_status, j.phase AS job_phase,
           j.error_code, j.config, kb.status AS kb_status,
           EXISTS (SELECT 1 FROM chunk_builds cb
                   WHERE cb.processing_run_id=a.run_id AND cb.status='completed') AS has_chunks,
           EXISTS (SELECT 1 FROM knowledge_base_documents m
                   WHERE m.kb_id=a.kb_id AND m.document_id=r.document_id) AS member,
           EXISTS (SELECT 1 FROM knowledge_base_vector_indexes x
                   JOIN vector_index_model_configs cfg ON cfg.index_id=x.id
                   JOIN knowledge_base_embedding_configs b ON b.kb_id=x.knowledge_base_id
                   JOIN chunk_builds cb ON cb.id=x.chunk_build_id AND cb.status='completed'
                     AND cb.chunk_count=x.chunk_count AND cb.document_id=x.document_id
                   WHERE x.knowledge_base_id=a.kb_id AND x.document_id=r.document_id
                     AND x.status='ready' AND cfg.config->>'fingerprint'=b.config->>'fingerprint') AS has_index
    FROM auto_index_requests a JOIN processing_runs r ON r.id=a.run_id
    JOIN knowledge_bases kb ON kb.id=a.kb_id
    LEFT JOIN vector_index_jobs j ON j.id=a.job_id
    WHERE a.run_id=:run
"""


def public_request(row):
    result = dict(row)
    member = result.pop("member")
    active_kb = result.pop("kb_status") == "active"
    ready = result.pop("has_index") and member and active_kb
    status = result["status"]
    reason = result["reason"]
    if not member:
        status, reason = "cancelled", "INDEX_MEMBERSHIP_CHANGED"
    elif status == "pending" and result["processing_status"] != "completed":
        status = "awaiting_processing"
        if result["processing_status"] in {"failed", "interrupted", "cancelled"}:
            reason = "PROCESSING_NOT_COMPLETED"
    elif status == "linked":
        status = result["job_status"] or "waiting"
        result["phase"] = result.pop("job_phase")
        reason = result["error_code"]
    if status in {"completed", "ready"}:
        status = "ready" if ready else "blocked"
        if not ready:
            reason = "INDEX_NOT_ACTIVE"
    result.pop("job_phase", None)
    result.pop("error_code")
    result["config"] = public_snapshot(result["config"])
    result.update(status=status, reason=reason, retrieval_ready=ready,
                  chunk_build_status="completed" if result.pop("has_chunks") else "pending",
                  can_retry=member and result["processing_status"] == "completed" and status in {"failed", "blocked"})
    return result


async def auto_index_status(conn, run_id: UUID, kb_id: UUID | None = None):
    if not await auto_index_schema_ready(conn):
        return []
    query = _STATUS_QUERY + (" AND a.kb_id=:kb" if kb_id else "") + " ORDER BY a.kb_id"
    args = {"run": run_id} if kb_id is None else {"run": run_id, "kb": kb_id}
    return [public_request(row) for row in (await conn.execute(text(query), args)).mappings()]


async def retry_auto_index(conn, kb_id: UUID, run_id: UUID, *, settings=None):
    key = {"run": run_id, "kb": kb_id}
    await conn.execute(text("SELECT id FROM knowledge_bases WHERE id=:kb FOR UPDATE"), key)
    rows = await auto_index_status(conn, run_id, kb_id)
    if not rows:
        raise ValueError("AUTO_INDEX_REQUEST_NOT_FOUND")
    request = rows[0]
    if request["status"] in {"pending", "queued", "running"}:
        return request
    if not request["can_retry"]:
        raise ValueError("AUTO_INDEX_RETRY_NOT_AVAILABLE")
    binding = await read_binding(conn, kb_id)
    if binding is not None:
        await resolve_locked_model(
            conn, settings or get_settings(), binding, "embedding", lock=True, affected_operation="auto_index",
        )
    await set_request(conn, key, "pending")
    return (await auto_index_status(conn, run_id, kb_id))[0]


async def retry_vector_index_job(db, settings, job_id: UUID):
    async with db.engine.begin() as conn:
        kb_id = (await conn.execute(text(
            "SELECT kb_id FROM vector_index_jobs WHERE id=:id"
        ), {"id": job_id})).scalar_one_or_none()
        if kb_id is None:
            raise ValueError("INDEX_JOB_NOT_FOUND")
        await conn.execute(text("SELECT id FROM knowledge_bases WHERE id=:kb FOR UPDATE"), {"kb": kb_id})
        job = (await conn.execute(text("SELECT * FROM vector_index_jobs WHERE id=:id"),
                                  {"id": job_id})).mappings().one_or_none()
        if job is None:
            raise ValueError("INDEX_JOB_NOT_FOUND")
        if job["status"] != "failed":
            raise ValueError("INDEX_RETRY_REQUIRES_FAILED_JOB")
        await resolve_locked_model(conn, settings, job["config"], "embedding", lock=True, affected_operation="manual_index")
        result = await submit_index_locked(
            conn, settings, kb_id=kb_id, run_id=job["run_id"], snapshot=job["config"],
            replaces_scope_id=job["replaces_scope_id"], existing_attempt=True, affected_operation="manual_index",
        )
        if await auto_index_schema_ready(conn):
            await conn.execute(text("""
                UPDATE auto_index_requests SET job_id=:new_job,status=:status,updated_at=now()
                WHERE job_id=:previous_job AND status='linked'
            """), {"previous_job": job_id, "new_job": (result.get("job") or {}).get("id"),
                   "status": "ready" if result["result"] == "ALREADY_INDEXED" else "linked"})
        return result
