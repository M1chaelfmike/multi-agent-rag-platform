"""Durable, explicit indexing and atomic publication of one ready index per PDF."""
from __future__ import annotations

import asyncio
from time import perf_counter
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB

from app.services import p5_vector_index as p5
from app.services.chunk_processor import chunk_config_from_settings
from app.services.chunk_repository import build_chunks_for_run
from app.services.kb_embedding import embedding_schema_ready, read_binding, require_index_binding
from app.services.model_dispatch import vector_schema_ready
from app.services.model_directory import registry_ready, resolve_locked_model, select_business
from app.services.model_registry import public_snapshot, select_model
from app.services.original_pdf_storage import make_minio_client
from app.services.retrieval_binding import validate_current_reranker


LEGACY_MODEL = "qwen3-embedding-0.6b"
LEGACY_DIMENSION = 1024


def legacy_model(settings):
    return select_model(settings, "embedding", "local", LEGACY_MODEL)


def collection_for_snapshot(snapshot: dict) -> str:
    if snapshot.get("fingerprint_version") == 2:
        return f'cdp_v4_s4_d{snapshot["dimension"]}_{snapshot["fingerprint"][:24]}'
    if (snapshot["provider"], snapshot["model"], snapshot["dimension"]) == ("local", LEGACY_MODEL, LEGACY_DIMENSION):
        return p5.collection_for(LEGACY_MODEL, LEGACY_DIMENSION)
    return f'cdp_v5_d{snapshot["dimension"]}_{snapshot["fingerprint"][:24]}'


async def active_index_rows(conn, columns: str, kb_id: UUID | None, order: str = ""):
    bound_schema = await embedding_schema_ready(conn)
    binding_join = "LEFT JOIN knowledge_base_embedding_configs b ON b.kb_id=x.knowledge_base_id" if bound_schema else ""
    binding_filter = "AND (b.config IS NULL OR c.config->>'fingerprint'=b.config->>'fingerprint')" if bound_schema else ""
    kb_filter = "AND x.knowledge_base_id=:kb" if kb_id is not None else ""
    return await conn.execute(text(f"""
        SELECT {columns}
        FROM knowledge_base_vector_indexes x
        JOIN knowledge_base_documents d ON d.kb_id=x.knowledge_base_id AND d.document_id=x.document_id
        LEFT JOIN vector_index_model_configs c ON c.index_id=x.id
        {binding_join}
        WHERE x.status='ready' {kb_filter} {binding_filter} {order}
    """), {"kb": kb_id} if kb_id is not None else {})


async def active_indexes(conn, kb_id: UUID) -> list[dict]:
    rows = await active_index_rows(conn, "x.*,COALESCE(c.vector_scope_id,x.id) AS vector_scope_id,c.config",
                                   kb_id, "ORDER BY x.id")
    return [dict(row) for row in rows.mappings()]


async def count_indexed_documents(conn) -> int:
    return (await active_index_rows(conn, "count(DISTINCT x.document_id)", None)).scalar_one()


def index_snapshot(settings, row: dict) -> dict:
    if row["config"] is not None:
        return row["config"]
    if (row["embedding_model"], row["embedding_dim"], row["collection_name"]) != (
        LEGACY_MODEL, LEGACY_DIMENSION, p5.collection_for(LEGACY_MODEL, LEGACY_DIMENSION)
    ):
        raise ValueError("LEGACY_EMBEDDING_ORIGIN_UNKNOWN")
    return legacy_model(settings).snapshot()


def get_compatibility(settings, active: list[dict], source_id: UUID, snapshot: dict) -> dict:
    current = next((row for row in active if row["source_file_id"] == source_id), None)
    if any(index_snapshot(settings, row)["fingerprint"] != snapshot["fingerprint"]
           for row in active if row["source_file_id"] != source_id):
        state = "kb_model_conflict"
    elif current is None:
        state = "ready_to_index"
    elif index_snapshot(settings, current)["fingerprint"] == snapshot["fingerprint"]:
        state = "compatible"
    else:
        state = "rebuild_required"
    return {"state": state, "selection": public_snapshot(snapshot), "index": public_index(settings, current)}


def public_index(settings, row: dict | None) -> dict | None:
    if row is None:
        return None
    return {key: row[key] for key in ("id", "source_file_id", "document_id", "chunk_build_id",
                                      "collection_name", "chunk_count", "status", "vector_scope_id")} | {
        "model_config": public_snapshot(index_snapshot(settings, row))}


async def run_source(conn, kb_id: UUID, run_id: UUID) -> dict:
    row = (await conn.execute(text("""
        SELECT d.source_file_id, d.id AS document_id
        FROM processing_runs r JOIN documents d ON d.id=r.document_id
        JOIN knowledge_base_documents k ON k.document_id=d.id AND k.kb_id=:kb
        JOIN knowledge_bases b ON b.id=k.kb_id
        WHERE r.id=:run AND r.status='completed' AND b.status='active'
    """), {"kb": kb_id, "run": run_id})).mappings().one_or_none()
    if row is None:
        raise ValueError("INDEX_RUN_NOT_COMPLETED_OR_OUTSIDE_KB")
    return dict(row)


async def check_compatibility(db, settings, kb_id: UUID, run_id: UUID, snapshot: dict) -> dict:
    async with db.engine.connect() as conn:
        source = await run_source(conn, kb_id, run_id)
        await require_index_binding(conn, kb_id, snapshot)
        return get_compatibility(settings, await active_indexes(conn, kb_id), source["source_file_id"], snapshot)


def public_job(row) -> dict:
    return dict(row) | {"config": public_snapshot(row["config"])}


async def get_job(db, job_id: UUID) -> dict | None:
    async with db.engine.connect() as conn:
        row = (await conn.execute(text("SELECT * FROM vector_index_jobs WHERE id=:id"),
                                  {"id": job_id})).mappings().one_or_none()
    return public_job(row) if row else None


async def list_jobs(db, kb_id: UUID) -> list[dict]:
    async with db.engine.connect() as conn:
        result = await conn.execute(text("""
            SELECT * FROM vector_index_jobs WHERE kb_id=:kb
            ORDER BY (status IN ('queued','running')) DESC,created_at DESC LIMIT 25
        """), {"kb": kb_id})
        return [public_job(row) for row in result.mappings()]


async def submit_job(db, settings, *, kb_id: UUID, run_id: UUID, snapshot: dict,
                     replaces_scope_id: UUID | None) -> dict:
    async with db.engine.begin() as conn:
        await conn.execute(text("SELECT id FROM knowledge_bases WHERE id=:kb FOR UPDATE"), {"kb": kb_id})
        return await submit_index_locked(conn, settings, kb_id=kb_id, run_id=run_id, snapshot=snapshot,
                                         replaces_scope_id=replaces_scope_id)


async def submit_index_locked(conn, settings, *, kb_id: UUID, run_id: UUID, snapshot: dict,
                              replaces_scope_id: UUID | None, build_chunks=None, existing_attempt=False,
                              affected_operation: str = "manual_index") -> dict:
    """Check and enqueue under the caller's knowledge-base row lock."""
    source = await run_source(conn, kb_id, run_id)
    await validate_current_reranker(conn, kb_id, snapshot)
    existing_binding = await read_binding(conn, kb_id) if await embedding_schema_ready(conn) else None
    await require_index_binding(conn, kb_id, snapshot)
    compatibility = get_compatibility(settings, await active_indexes(conn, kb_id),
                                      source["source_file_id"], snapshot)
    state, current = compatibility["state"], compatibility["index"]
    if state == "kb_model_conflict":
        raise ValueError("INDEX_KB_MODEL_CONFLICT")
    if await embedding_schema_ready(conn) and state == "rebuild_required":
        raise ValueError("KB_EMBEDDING_REBUILD_REQUIRED")
    await require_index_binding(conn, kb_id, snapshot, initialize=True)
    if state == "compatible":
        return {"result": "ALREADY_INDEXED", "index": current}
    if state == "rebuild_required" and replaces_scope_id != current["vector_scope_id"]:
        raise ValueError("INDEX_EXPLICIT_REBUILD_REQUIRED")
    if state == "ready_to_index" and replaces_scope_id is not None:
        raise ValueError("INDEX_ACTIVE_VERSION_CHANGED")
    queued = (await conn.execute(text("""
        SELECT * FROM vector_index_jobs WHERE kb_id=:kb AND source_file_id=:source
        AND status IN ('queued','running')
    """), {"kb": kb_id, "source": source["source_file_id"]})).mappings().one_or_none()
    if queued:
        if (queued["config"]["fingerprint"] != snapshot["fingerprint"]
                or queued["replaces_scope_id"] != replaces_scope_id):
            raise ValueError("INDEX_OTHER_MODEL_JOB_PENDING")
        return {"result": "ALREADY_QUEUED", "job": public_job(queued)}
    if await registry_ready(conn):
        if not existing_attempt and existing_binding is None:
            await select_business(
                conn, settings, "embedding", snapshot["provider"], snapshot["model"],
                lock=True, allow_hidden=False, affected_operation=affected_operation,
            )
        await resolve_locked_model(
            conn, settings, snapshot, "embedding", lock=True, affected_operation=affected_operation,
        )
    build = current["chunk_build_id"] if current else None
    if build_chunks is not None:
        build = await build_chunks()
    stmt = text("""
        INSERT INTO vector_index_jobs
            (id,kb_id,source_file_id,run_id,chunk_build_id,config,replaces_scope_id,status,phase)
        VALUES (:id,:kb,:source,:run,:build,:config,:replaces,'queued','queued')
        RETURNING *
    """).bindparams(bindparam("config", type_=JSONB()))
    job = (await conn.execute(stmt, {"id": uuid4(), "kb": kb_id, "source": source["source_file_id"],
        "run": run_id, "build": build, "config": snapshot, "replaces": replaces_scope_id})).mappings().one()
    return {"result": "QUEUED", "job": public_job(job)}


async def update_job(db, job_id, **fields) -> None:
    allowed = {"phase", "status", "chunk_build_id", "completed_chunks", "total_chunks", "error_code", "timings_ms"}
    if not fields.keys() <= allowed:
        raise ValueError("INDEX_JOB_UPDATE_INVALID")
    assignments = ",".join(f"{key}=:{key}" for key in fields)
    statement = text(f"UPDATE vector_index_jobs SET {assignments},updated_at=now() WHERE id=:id AND status='running'")
    if "timings_ms" in fields:
        statement = statement.bindparams(bindparam("timings_ms", type_=JSONB()))
    async with db.engine.begin() as conn:
        await conn.execute(statement, {"id": job_id, **fields})


async def publish_index(conn, job, plan, build_id, index_id) -> None:
    membership = (await conn.execute(text("""
        SELECT kb.status FROM knowledge_bases kb
        JOIN knowledge_base_documents k ON k.kb_id=kb.id
        WHERE kb.id=:kb AND k.document_id=:doc FOR SHARE OF kb,k
    """), {"kb": job["kb_id"], "doc": UUID(plan["document_id"])})).scalar_one_or_none()
    if membership != "active":
        raise ValueError("INDEX_MEMBERSHIP_CHANGED")
    status = (await conn.execute(text(
        "SELECT status FROM vector_index_jobs WHERE id=:id FOR UPDATE"
    ), {"id": job["id"]})).scalar_one_or_none()
    if status != "running":
        raise ValueError("INDEX_JOB_NO_LONGER_RUNNING")
    await require_index_binding(conn, job["kb_id"], job["config"])
    existing = (await conn.execute(text("""
        SELECT x.id,x.status,COALESCE(c.vector_scope_id,x.id) AS scope,c.config
        FROM knowledge_base_vector_indexes x LEFT JOIN vector_index_model_configs c ON c.index_id=x.id
        WHERE x.id=:id
    """), {"id": index_id})).mappings().one_or_none()
    scope = existing["scope"] if existing and existing["status"] == "ready" else None
    if scope and await embedding_schema_ready(conn):
        binding = await read_binding(conn, job["kb_id"])
        if binding and (existing["config"] or {}).get("fingerprint") != binding["fingerprint"]:
            scope = None
    if scope != job["replaces_scope_id"]:
        raise ValueError("INDEX_ACTIVE_VERSION_CHANGED")
    await write_index(conn, job["kb_id"], plan, build_id, index_id, job["id"], job["config"])
    await conn.execute(text("""
        UPDATE vector_index_jobs SET status='completed',phase='published',updated_at=now()
        WHERE id=:id
    """), {"id": job["id"]})


async def write_index(conn, kb_id, plan, build_id, index_id, scope_id, snapshot) -> None:
    await conn.execute(text("""
        INSERT INTO knowledge_base_vector_indexes
            (id,knowledge_base_id,source_file_id,document_id,chunk_build_id,collection_name,
             embedding_model,embedding_dim,chunk_count,status,indexed_at)
        VALUES (:id,:kb,:source,:doc,:build,:collection,:model,:dim,:count,'ready',now())
        ON CONFLICT (knowledge_base_id,source_file_id) DO UPDATE SET
            document_id=EXCLUDED.document_id,chunk_build_id=EXCLUDED.chunk_build_id,
            collection_name=EXCLUDED.collection_name,embedding_model=EXCLUDED.embedding_model,
            embedding_dim=EXCLUDED.embedding_dim,chunk_count=EXCLUDED.chunk_count,
            status='ready',indexed_at=now(),updated_at=now(),last_error_code=NULL
    """), {"id": index_id, "kb": kb_id, "source": UUID(plan["source_file_id"]),
            "doc": UUID(plan["document_id"]), "build": build_id, "collection": plan["collection_name"],
            "model": plan["embedding_model"], "dim": plan["embedding_dim"], "count": plan["chunk_count_requested"]})
    stmt = text("""
        INSERT INTO vector_index_model_configs (index_id,vector_scope_id,config) VALUES (:id,:scope,:config)
        ON CONFLICT (index_id) DO UPDATE SET vector_scope_id=EXCLUDED.vector_scope_id,config=EXCLUDED.config
    """).bindparams(bindparam("config", type_=JSONB()))
    await conn.execute(stmt, {"id": index_id, "scope": scope_id, "config": snapshot})


async def execute_job(db, settings, job) -> None:
    async with db.engine.connect() as conn:
        model = await resolve_locked_model(conn, settings, job["config"], "embedding", affected_operation="manual_index")
    async with db.engine.connect() as lock:
        acquired = (await lock.execute(text("SELECT pg_try_advisory_lock(:key)"),
                                       {"key": p5.lock_key(job["kb_id"])})).scalar_one()
        await lock.commit()
        if not acquired:
            await update_job(db, job["id"], status="queued", phase="queued")
            await asyncio.sleep(1)
            return
        try:
            await lock.execute(text("SELECT id FROM knowledge_bases WHERE id=:kb FOR UPDATE"), {"kb": job["kb_id"]})
            await validate_current_reranker(lock, job["kb_id"], job["config"])
            await require_index_binding(lock, job["kb_id"], job["config"])
            active = await active_indexes(lock, job["kb_id"])
            state = get_compatibility(settings, active, job["source_file_id"], job["config"])
            if state["state"] == "kb_model_conflict":
                raise ValueError("INDEX_KB_MODEL_CONFLICT")
            if await embedding_schema_ready(lock) and state["state"] == "rebuild_required":
                raise ValueError("KB_EMBEDDING_REBUILD_REQUIRED")
            await require_index_binding(lock, job["kb_id"], job["config"], initialize=True)
            target_collection = collection_for_snapshot(job["config"])
            collection_already_ready = bool((await lock.execute(text("""
                SELECT EXISTS (SELECT 1 FROM knowledge_base_vector_indexes
                    WHERE status='ready' AND collection_name=:collection)
            """), {"collection": target_collection})).scalar_one())
            await lock.commit()
            if state["state"] == "compatible":
                await update_job(db, job["id"], status="completed", phase="already_indexed")
                return
            valid = (state["state"] == "ready_to_index" and job["replaces_scope_id"] is None
                     or state["state"] == "rebuild_required"
                     and job["replaces_scope_id"] == state["index"]["vector_scope_id"])
            if not valid:
                raise ValueError("INDEX_ACTIVE_VERSION_CHANGED")
            build_id = job["chunk_build_id"]
            timings = dict(job.get("timings_ms") or {})
            if build_id is None:
                started = perf_counter()
                built = await build_chunks_for_run(db, run_id=job["run_id"], minio_client=make_minio_client(settings),
                                                   config=chunk_config_from_settings(settings), apply=True)
                timings["chunk_build"] = (perf_counter() - started) * 1000
                build_id = UUID(built["chunk_build_id"])
            plan = await p5.load_plan(db, job["kb_id"], build_id, model.model, model.dimension,
                                      enforce_legacy_identity=False)
            if UUID(plan["source_file_id"]) != job["source_file_id"]:
                raise ValueError("INDEX_CHUNK_SOURCE_MISMATCH")
            # Safe stage boundary: re-verify Embedding availability after chunk build and before
            # invoking the external embedding provider so a disabled model makes zero external calls.
            async with db.engine.connect() as conn:
                model = await resolve_locked_model(
                    conn, settings, job["config"], "embedding", affected_operation="manual_index",
                )
            index_id = UUID(plan["index_id"])
            plan["index_id"], plan["collection_name"] = str(job["id"]), collection_for_snapshot(job["config"])
            await update_job(db, job["id"], phase="embedding", chunk_build_id=build_id,
                             completed_chunks=0, total_chunks=len(plan["_chunks"]))
            loop = asyncio.get_running_loop()

            def report(completed):
                asyncio.run_coroutine_threadsafe(update_job(db, job["id"], completed_chunks=completed), loop).result()

            measurements = {}
            try:
                publish_kwargs = {
                    "milvus_uri": settings.CDP_MILVUS_URI,
                    "milvus_token": settings.CDP_MILVUS_TOKEN.get_secret_value(),
                    "embedding_base_url": model.endpoint,
                    "embedding_model": model.model,
                    "embedding_api_key": model.token.get_secret_value(),
                    "batch_size": int(getattr(settings, "CDP_EMBEDDING_BATCH_SIZE", 4)),
                    "timeout": model.timeout_seconds,
                    "embedding_retries": model.max_retries,
                    "progress": report,
                    "timings": measurements,
                }
                if collection_already_ready:
                    publish_kwargs["require_existing_collection"] = True
                from app.services.model_calls import call_context
                with call_context(manager=db, purpose="embedding_build", job_id=job["id"],
                                  resource_id=job["kb_id"], provider_id=model.provider,
                                  model_id=model.registry_id):
                    await asyncio.to_thread(p5.publish_vectors, plan, **publish_kwargs)
            finally:
                if "timings_ms" in job and (timings or measurements):
                    await update_job(db, job["id"], timings_ms={
                        key: round(value, 2) for key, value in {**timings, **measurements}.items()
                    })
            await update_job(db, job["id"], phase="publishing")
            async with lock.begin():
                await resolve_locked_model(
                    lock, settings, job["config"], "embedding", lock=True, affected_operation="manual_index",
                )
                await publish_index(lock, job, plan, build_id, index_id)
        finally:
            if lock.in_transaction():
                await lock.rollback()
            await lock.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": p5.lock_key(job["kb_id"])})
            await lock.commit()


async def index_job_once(db, settings) -> bool:
    # Called by the existing P3 process after it acquires its exclusive Worker guard.
    from app.services.infrastructure_clients import active_infrastructure
    from app.services.infrastructure_configuration import eligible_vector_job

    async with db.engine.begin() as conn:
        if not await vector_schema_ready(conn):
            return False
        if active_infrastructure.get() is not None:
            selected = await eligible_vector_job(conn, settings, "vector_index_jobs")
            if selected is None:
                return False
            job = (await conn.execute(text("""
                UPDATE vector_index_jobs SET status='running',phase='chunks',updated_at=now()
                WHERE id=:id RETURNING *
            """), {"id": selected})).mappings().one()
        else:
            job = (await conn.execute(text("""
            UPDATE vector_index_jobs SET status='running',phase='chunks',updated_at=now()
            WHERE id=(SELECT id FROM vector_index_jobs WHERE status IN ('running','queued')
                ORDER BY (status='running') DESC,created_at FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING *
            """))).mappings().one_or_none()
    if job is None:
        return False
    try:
        await execute_job(db, settings, dict(job))
    except Exception as exc:
        message = str(exc)
        code = message if message.isupper() and message.replace("_", "").isalnum() else "INDEX_JOB_FAILED"
        await update_job(db, job["id"], status="failed", phase="failed", error_code=code[:100])
        print(f"VECTOR_INDEX_JOB_FAILED {job['id']} {code[:100]} {type(exc).__name__}", flush=True)
    return True
