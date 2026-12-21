"""Stage new vectors per document and switch the whole knowledge base together."""
import asyncio
from uuid import UUID, uuid4, uuid5

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.services import p5_vector_index as p5
from app.core.config import get_settings
from app.services.kb_embedding import embedding_schema_ready, read_binding, rebuild_pending, write_binding
from app.services.model_availability import evaluate_kb_availability
from app.services.model_directory import DirectoryError, find_model, get_model, public_model, resolve_locked_model, select_business
from app.services.model_registry import embedding_binding_snapshot, public_snapshot
from app.services.retrieval_binding import (
    choose_reranker, ensure_reranker_provider, lock_active_kb, read_reranker, reranker_state,
    retrieval_schema_ready, save_reranker, validate_provider,
)
from app.services.vector_index_jobs import active_indexes, collection_for_snapshot, write_index


def public_rebuild(row):
    if row is None:
        return None
    fields = ("id", "status", "completed_chunks", "total_chunks", "error_code", "created_at", "updated_at")
    result = {key: row[key] for key in fields} | {
        "target": public_snapshot(row["config"]), "documents": len(row["targets"]),
    }
    plan = row.get("retrieval_plan")
    if plan and plan["change"]:
        result["target_reranker"] = public_snapshot(plan["model"])
    return result


async def embedding_state(db, kb_id, settings=None):
    async with db.engine.connect() as conn:
        await conn.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
        status = (await conn.execute(text("SELECT status FROM knowledge_bases WHERE id=:kb"),
                                     {"kb": kb_id})).scalar_one_or_none()
        if status is None:
            return None
        current = await read_binding(conn, kb_id)
        latest = (await conn.execute(text("""
            SELECT * FROM knowledge_base_embedding_rebuilds
            WHERE kb_id=:kb ORDER BY created_at DESC,id DESC LIMIT 1
        """), {"kb": kb_id})).mappings().one_or_none()
        result = {"binding": public_snapshot(current), "indexed_documents": len(await active_indexes(conn, kb_id)),
                  "rebuild": public_rebuild(latest)}
        if await retrieval_schema_ready(conn):
            settings = settings or get_settings()
            reranker_binding = await read_reranker(conn, kb_id)
            result["reranker_binding"] = await reranker_state(conn, settings, reranker_binding)
            result["legacy_binding"] = bool(current and current.get("fingerprint_version") != 2)
            row = await find_model(conn, current["provider"], "embedding", current["model"]) if current else None
            result["embedding_model"] = public_model(settings, row) if row else None
            reranker_row = None
            if reranker_binding and reranker_binding["model_id"] is not None:
                try:
                    reranker_row = await get_model(conn, reranker_binding["model_id"])
                except DirectoryError:
                    reranker_row = None
            result["availability"] = await evaluate_kb_availability(
                conn,
                settings,
                binding=current,
                embedding_row=row,
                reranker_binding=reranker_binding,
                reranker_row=reranker_row,
            )
        return result


async def ensure_no_index_jobs(conn, kb_id):
    pending = (await conn.execute(text("""
        SELECT EXISTS (SELECT 1 FROM vector_index_jobs WHERE kb_id=:kb AND status IN ('queued','running'))
    """), {"kb": kb_id})).scalar_one()
    if pending:
        raise ValueError("KNOWLEDGE_BASE_INDEXING")


async def embedding_target(conn, settings, target, selection, *, s4, affected_operation: str = "embedding_rebuild"):
    if selection is None:
        if s4:
            validate_provider(target["provider"])
            await select_business(
                conn, settings, "embedding", target["provider"], target["model"],
                lock=True, affected_operation=affected_operation,
            )
            await resolve_locked_model(conn, settings, target, "embedding", lock=True, affected_operation=affected_operation)
        return target
    model_id = getattr(selection, "embedding_model_id", None)
    if model_id is not None and not s4:
        raise DirectoryError("KB_RETRIEVAL_MIGRATION_REQUIRED", 503)
    if s4 and selection.provider:
        validate_provider(selection.provider)
    model = await select_business(
        conn, settings, "embedding", selection.provider, selection.model,
        lock=True, model_id=model_id, affected_operation=affected_operation,
    )
    if not s4:
        return model.task_snapshot()
    validate_provider(model.provider)
    return embedding_binding_snapshot(model)


async def plan_reranker(conn, settings, kb_id, target, selection, *, s4, affected_operation: str = "embedding_rebuild"):
    change = selection is not None and "reranker_model_id" in selection.model_fields_set
    if not s4:
        if change:
            raise DirectoryError("KB_RETRIEVAL_MIGRATION_REQUIRED", 503)
        return None, None
    current = await read_reranker(conn, kb_id)
    model = None
    if change:
        if selection.reranker_model_id:
            model = await choose_reranker(
                conn, settings, target, model_id=selection.reranker_model_id,
                lock=True, affected_operation=affected_operation,
            )
    elif current:
        await ensure_reranker_provider(conn, target, current["model_id"])
    plan = {"version": current["version"] if current else 0, "change": change,
            "model": model.task_snapshot() if model else None}
    return current, plan


async def configure_embedding(db, kb_id, target=None, *, settings=None, selection=None):
    async with db.engine.begin() as conn:
        await lock_active_kb(conn, kb_id)
        settings = settings or get_settings()
        s4 = await retrieval_schema_ready(conn)
        target = await embedding_target(conn, settings, target, selection, s4=s4)
        current_ranker, plan = await plan_reranker(conn, settings, kb_id, target, selection, s4=s4)
        bound = await read_binding(conn, kb_id)
        if (bound and bound.get("fingerprint_version") == target.get("fingerprint_version") == 2
                and bound["fingerprint"] == target["fingerprint"]):
            await resolve_locked_model(conn, settings, bound, "embedding")
        same = bound and (bound["fingerprint"] == target["fingerprint"] or
                          bound["fingerprint"] == target.get("transport_fingerprint"))
        if same and not (plan and plan["change"]):
            return
        if await rebuild_pending(conn, kb_id):
            raise ValueError("KB_EMBEDDING_REBUILD_IN_PROGRESS")
        if not same:
            await ensure_no_index_jobs(conn, kb_id)
            if await active_indexes(conn, kb_id):
                raise ValueError("KB_EMBEDDING_REBUILD_REQUIRED")
            await write_binding(conn, kb_id, target)
        if plan and plan["change"]:
            model_id = UUID(plan["model"]["registry_id"]) if plan["model"] else None
            await save_reranker(conn, kb_id, current_ranker, model_id, source="settings")


def index_targets(indexes):
    fields = ("id", "source_file_id", "document_id", "chunk_build_id", "vector_scope_id")
    return [{key: str(row[key]) for key in fields} | {"chunk_count": row["chunk_count"]}
            for row in sorted(indexes, key=lambda row: str(row["id"]))]


async def submit_rebuild(db, kb_id, target=None, *, settings=None, selection=None):
    async with db.engine.begin() as conn:
        await lock_active_kb(conn, kb_id)
        settings = settings or get_settings()
        s4 = await retrieval_schema_ready(conn)
        target = await embedding_target(conn, settings, target, selection, s4=s4)
        _, plan = await plan_reranker(conn, settings, kb_id, target, selection, s4=s4)
        current = await read_binding(conn, kb_id)
        if not current or current["fingerprint"] == target["fingerprint"]:
            raise ValueError("KB_EMBEDDING_REBUILD_TARGET_UNCHANGED")
        existing = (await conn.execute(text("""
            SELECT * FROM knowledge_base_embedding_rebuilds WHERE kb_id=:kb AND status IN ('queued','running')
        """), {"kb": kb_id})).mappings().one_or_none()
        if existing:
            if existing["config"]["fingerprint"] != target["fingerprint"] or existing.get("retrieval_plan") != plan:
                raise ValueError("KB_EMBEDDING_REBUILD_IN_PROGRESS")
            return public_rebuild(existing)
        await ensure_no_index_jobs(conn, kb_id)
        targets = index_targets(await active_indexes(conn, kb_id))
        if not targets:
            raise ValueError("KB_EMBEDDING_REBUILD_EMPTY")
        plan_column, plan_value = (",retrieval_plan", ",:plan") if s4 else ("", "")
        stmt = text(f"""
            INSERT INTO knowledge_base_embedding_rebuilds
                (id,kb_id,source_fingerprint,config,targets,status,total_chunks{plan_column})
            VALUES (:id,:kb,:source,:config,:targets,'queued',:total{plan_value})
            RETURNING *
        """).bindparams(bindparam("config", type_=JSONB()), bindparam("targets", type_=JSONB()))
        if s4:
            stmt = stmt.bindparams(bindparam("plan", type_=JSONB()))
        row = (await conn.execute(stmt, {"id": uuid4(), "kb": kb_id, "source": current["fingerprint"],
                                        "config": target, "targets": targets, "plan": plan,
                                        "total": sum(item["chunk_count"] for item in targets)})).mappings().one()
        return public_rebuild(row)


async def check_rebuild_targets(conn, job):
    await lock_active_kb(conn, job["kb_id"])
    bound = await read_binding(conn, job["kb_id"])
    if not bound or bound["fingerprint"] != job["source_fingerprint"]:
        raise ValueError("KB_EMBEDDING_BINDING_CHANGED")
    if index_targets(await active_indexes(conn, job["kb_id"])) != job["targets"]:
        raise ValueError("KB_EMBEDDING_INDEX_SET_CHANGED")
    if not await retrieval_schema_ready(conn):
        return None
    current = await read_reranker(conn, job["kb_id"])
    plan = job.get("retrieval_plan")
    if plan and plan["version"] != (current["version"] if current else 0):
        raise ValueError("KB_RERANKER_BINDING_CHANGED")
    if current and not (plan and plan["change"]):
        await ensure_reranker_provider(conn, job["config"], current["model_id"])
    return current


async def update_progress(db, job_id, count):
    async with db.engine.begin() as conn:
        await conn.execute(text("""
            UPDATE knowledge_base_embedding_rebuilds SET completed_chunks=:count,updated_at=now() WHERE id=:id
        """), {"count": count, "id": job_id})


async def stage_indexes(db, settings, job, model):
    staged = []
    done = 0
    loop = asyncio.get_running_loop()

    def report(completed):
        asyncio.run_coroutine_threadsafe(update_progress(db, job["id"], done + completed), loop).result()

    for target in job["targets"]:
        # Safe stage boundary: re-verify target Embedding availability before each document
        # so disabling a model stops subsequent provider calls without interrupting threads.
        async with db.engine.connect() as conn:
            await resolve_locked_model(conn, settings, job["config"], "embedding", affected_operation="embedding_rebuild")
        build_id = UUID(target["chunk_build_id"])
        plan = await p5.load_plan(db, job["kb_id"], build_id, model.model, model.dimension,
                                  enforce_legacy_identity=False)
        if (plan["index_id"], plan["source_file_id"], plan["document_id"], plan["chunk_count_requested"]) != (
                target["id"], target["source_file_id"], target["document_id"], target["chunk_count"]):
            raise ValueError("KB_EMBEDDING_INDEX_SOURCE_CHANGED")
        scope = uuid5(job["id"], target["source_file_id"])
        plan["index_id"], plan["collection_name"] = str(scope), collection_for_snapshot(job["config"])
        await asyncio.to_thread(
            p5.publish_vectors, plan, milvus_uri=settings.CDP_MILVUS_URI,
            milvus_token=settings.CDP_MILVUS_TOKEN.get_secret_value(), embedding_base_url=model.endpoint,
            embedding_model=model.model, embedding_api_key=model.token.get_secret_value(), progress=report,
            batch_size=int(getattr(settings, "CDP_EMBEDDING_BATCH_SIZE", 4)),
            timeout=model.timeout_seconds, embedding_retries=model.max_retries)
        done += plan["chunk_count_requested"]
        del plan["_chunks"]
        staged.append((plan, build_id, UUID(target["id"]), scope))
    return staged


async def execute_rebuild(db, settings, job):
    key = {"key": p5.lock_key(job["kb_id"])}
    async with db.engine.connect() as conn:
        acquired = (await conn.execute(text("SELECT pg_try_advisory_lock(:key)"), key)).scalar_one()
        await conn.commit()
        if not acquired:
            # Another worker may be staging this same job. Leave its state and progress intact.
            await asyncio.sleep(1)
            return
        try:
            async with conn.begin():
                status = (await conn.execute(text("SELECT status FROM knowledge_base_embedding_rebuilds WHERE id=:id"),
                                             {"id": job["id"]})).scalar_one_or_none()
                if status != "running":
                    return
                await check_rebuild_targets(conn, job)
                model = await resolve_locked_model(
                    conn, settings, job["config"], "embedding", affected_operation="embedding_rebuild",
                )
                initial_plan = job.get("retrieval_plan")
                if initial_plan and initial_plan["change"] and initial_plan["model"]:
                    await choose_reranker(
                        conn, settings, job["config"], model_id=UUID(initial_plan["model"]["registry_id"]),
                        lock=False, allow_hidden=True, affected_operation="embedding_rebuild",
                    )
                await conn.execute(text("UPDATE knowledge_base_embedding_rebuilds SET completed_chunks=0 WHERE id=:id"),
                                   {"id": job["id"]})
            staged = await stage_indexes(db, settings, job, model)
            async with conn.begin():
                current_ranker = await check_rebuild_targets(conn, job)
                await resolve_locked_model(
                    conn, settings, job["config"], "embedding", lock=True, affected_operation="embedding_rebuild",
                )
                plan = job.get("retrieval_plan")
                if plan and plan["change"]:
                    model_id = None
                    if plan["model"]:
                        model_id = UUID(plan["model"]["registry_id"])
                        await choose_reranker(
                            conn, settings, job["config"], model_id=model_id,
                            lock=True, allow_hidden=True, affected_operation="embedding_rebuild",
                        )
                        await resolve_locked_model(
                            conn, settings, plan["model"], "reranker", lock=True, affected_operation="embedding_rebuild",
                        )
                    await save_reranker(conn, job["kb_id"], current_ranker, model_id, source="rebuild")
                for plan, build_id, index_id, scope in staged:
                    await write_index(conn, job["kb_id"], plan, build_id, index_id, scope, job["config"])
                await write_binding(conn, job["kb_id"], job["config"])
                await conn.execute(text("""
                    UPDATE knowledge_base_embedding_rebuilds
                    SET status='completed',completed_chunks=total_chunks,updated_at=now() WHERE id=:id
                """), {"id": job["id"]})
        except Exception as exc:
            async with conn.begin():
                await record_rebuild_failure(conn, job["id"], exc)
        finally:
            if conn.in_transaction():
                await conn.rollback()
            await conn.execute(text("SELECT pg_advisory_unlock(:key)"), key)
            await conn.commit()


async def record_rebuild_failure(conn, job_id, exc):
    message = str(exc)
    code = message[:100] if message.isupper() and message.replace("_", "").isalnum() else "KB_EMBEDDING_REBUILD_FAILED"
    await conn.execute(text("""
        UPDATE knowledge_base_embedding_rebuilds SET status='failed',error_code=:code,updated_at=now()
        WHERE id=:id AND status='running'
    """), {"id": job_id, "code": code})
    print(f"KB_EMBEDDING_REBUILD_FAILED {job_id} {code} {type(exc).__name__}", flush=True)


async def embedding_rebuild_once(db, settings):
    from app.services.infrastructure_clients import active_infrastructure
    from app.services.infrastructure_configuration import eligible_vector_job

    async with db.engine.begin() as conn:
        if not await embedding_schema_ready(conn):
            return False
        if active_infrastructure.get() is not None:
            selected = await eligible_vector_job(conn, settings, "knowledge_base_embedding_rebuilds")
            if selected is None:
                return False
            row = (await conn.execute(text("""
                UPDATE knowledge_base_embedding_rebuilds SET status='running',updated_at=now()
                WHERE id=:id RETURNING *
            """), {"id": selected})).mappings().one()
        else:
            row = (await conn.execute(text("""
            UPDATE knowledge_base_embedding_rebuilds SET status='running',updated_at=now()
            WHERE id=(SELECT id FROM knowledge_base_embedding_rebuilds WHERE status IN ('queued','running')
                      ORDER BY (status='running') DESC,created_at FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING *
            """))).mappings().one_or_none()
    if row is None:
        return False
    try:
        await execute_rebuild(db, settings, dict(row))
    except Exception as exc:
        async with db.engine.begin() as conn:
            await record_rebuild_failure(conn, row["id"], exc)
    return True
