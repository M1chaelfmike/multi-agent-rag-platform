"""Model selection, index jobs, and read-only knowledge base retrieval."""
from typing import Annotated
from time import perf_counter
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.core.config import Settings, get_settings
from app.api.authentication import Identity, SystemAdmin
from app.api.task_access import TaskCenterAccess
from app.db.session import get_database_manager
from app.db.bootstrap_runtime import bootstrap_store
from app.services.auto_index import auto_index_schema_ready, retry_vector_index_job
from app.services.p3_execution_switch import get_execution_mode
from app.schemas.model_dispatch import EmbeddingSelection, IndexSelection, RerankerBindingUpdate, SearchSelection
from app.services.embedding_rebuilds import configure_embedding, embedding_state, submit_rebuild
from app.services.kb_embedding import embedding_schema_ready, read_binding
from app.services.keyword_retrieval import keyword_search, reciprocal_rank_fusion
from app.services.model_availability import ModelUnavailableError
from app.services.model_dispatch import vector_schema_ready
from app.services.model_directory import DirectoryError, business_choices, resolve_locked_model, select_business
from app.services.model_registry import ModelError, embedding_binding_snapshot, public_snapshot, rerank
from app.services.retrieval_binding import (
    change_reranker, default_retrieval, retrieval_schema_ready, search_reranker, validate_provider,
)
from app.services.p5_vector_search import load_scope, retrieve
from app.services.infrastructure_configuration import operation
from app.services.vector_index_jobs import (
    active_indexes, check_compatibility, count_indexed_documents, get_job, legacy_model, list_jobs, public_index,
    submit_job,
)


router = APIRouter(tags=["Models and vector search"])
Config = Annotated[Settings, Depends(get_settings)]


def require_console_origin(request: Request, settings: Settings) -> None:
    origin = request.headers.get("origin")
    if origin is None:
        return
    configured = urlsplit(settings.ASSET_BASE_URL)
    allowed = {f"{configured.scheme}://{configured.netloc}"}
    if configured.hostname in {"127.0.0.1", "localhost"}:
        port = f":{configured.port}" if configured.port else ""
        allowed.update({f"{configured.scheme}://{host}{port}" for host in ("127.0.0.1", "localhost")})
    if origin not in allowed:
        raise HTTPException(403, "CONSOLE_ORIGIN_NOT_ALLOWED")


async def require_vector_schema(db) -> None:
    async with db.engine.connect() as conn:
        if not await vector_schema_ready(conn):
            raise HTTPException(503, "MODEL_DISPATCH_MIGRATION_REQUIRED")


async def require_embedding_schema(db) -> None:
    async with db.engine.connect() as conn:
        if not await embedding_schema_ready(conn):
            raise HTTPException(503, "KB_EMBEDDING_MIGRATION_REQUIRED")


async def model_for_index(db, settings, kb_id, payload, *, affected_operation: str = "manual_index"):
    async with db.engine.connect() as conn:
        binding = await read_binding(conn, kb_id) if await embedding_schema_ready(conn) else None
        if binding:
            if payload.provider and (payload.provider, payload.model) != (binding["provider"], binding["model"]):
                raise ValueError("KB_EMBEDDING_MISMATCH")
            await resolve_locked_model(conn, settings, binding, "embedding", affected_operation=affected_operation)
            return binding
        if payload.provider is None:
            raise ValueError("KB_EMBEDDING_NOT_BOUND")
        model = await select_business(
            conn, settings, "embedding", payload.provider, payload.model,
            affected_operation=affected_operation,
        )
        if await retrieval_schema_ready(conn):
            validate_provider(model.provider)
            return embedding_binding_snapshot(model)
        return model.task_snapshot()


@router.get("/retrieval/defaults")
async def retrieval_defaults(settings: Config, actor: Identity, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with get_database_manager().engine.connect() as conn:
        if not await retrieval_schema_ready(conn):
            raise HTTPException(503, "KB_RETRIEVAL_MIGRATION_REQUIRED")
        defaults = await default_retrieval(conn, settings)
        choices = {str(item["id"]): item for item in await business_choices(conn, settings)}
        result = {"search": defaults["search"], "provider": None, "error": None}
        for purpose in ("embedding", "reranker"):
            selected = defaults.get(purpose) or {}
            choice = choices.get(str(selected.get("registry_id")))
            if not choice or choice["purpose"] != purpose:
                return {**result, "embedding": None, "reranker": None, "error": "DEFAULT_UNAVAILABLE"}
            result[purpose] = {"registry_id": choice["id"], "provider": choice["provider"],
                               "model": choice["model"], "dimension": choice["dimension"]}
        result["provider"] = result["embedding"]["provider"]
        return result


@router.get("/knowledge-bases/{kb_id}/embedding")
async def get_kb_embedding(kb_id: UUID, settings: Config, _task_access: TaskCenterAccess):
    db = get_database_manager()
    await require_embedding_schema(db)
    data = await embedding_state(db, kb_id, settings)
    if data is None:
        raise HTTPException(404, "KB_EMBEDDING_KB_NOT_FOUND")
    return data


@router.put("/knowledge-bases/{kb_id}/embedding")
async def set_kb_embedding(kb_id: UUID, payload: EmbeddingSelection, request: Request, settings: Config):
    require_console_origin(request, settings)
    db = get_database_manager()
    await require_embedding_schema(db)
    try:
        await configure_embedding(db, kb_id, settings=settings, selection=payload)
        return await embedding_state(db, kb_id, settings)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/knowledge-bases/{kb_id}/embedding/rebuild", status_code=202)
async def rebuild_kb_embedding(
    kb_id: UUID,
    payload: EmbeddingSelection,
    request: Request,
    settings: Config,
    _task_access: TaskCenterAccess,
):
    require_console_origin(request, settings)
    db = get_database_manager()
    await require_embedding_schema(db)
    try:
        return await submit_rebuild(db, kb_id, settings=settings, selection=payload)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.put("/knowledge-bases/{kb_id}/reranker")
async def set_kb_reranker(kb_id: UUID, payload: RerankerBindingUpdate, request: Request, settings: Config):
    require_console_origin(request, settings)
    try:
        async with get_database_manager().engine.begin() as conn:
            result = await change_reranker(conn, settings, kb_id, payload.reranker_model_id, payload.version)
        return {"reranker_binding": result}
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


@router.get("/studio/indexed-count")
async def studio_indexed_count(actor: SystemAdmin, response: Response):
    response.headers["Cache-Control"] = "no-store"
    db = get_database_manager()
    await require_vector_schema(db)
    async with db.engine.connect() as conn:
        return {"indexed_documents": await count_indexed_documents(conn)}


@router.get("/studio/upload-limits")
async def studio_upload_limits(settings: Config):
    supported = False
    if get_execution_mode() == "durable":
        async with get_database_manager().engine.connect() as conn:
            supported = await auto_index_schema_ready(conn)
    return {"max_files": settings.MAX_FILES_PER_BATCH, "max_size_mb": settings.MAX_FILE_SIZE_MB,
            "auto_index_supported": supported}


@router.get("/knowledge-bases/{kb_id}/vector-indexes")
async def indexes(kb_id: UUID, settings: Config):
    db = get_database_manager()
    await require_vector_schema(db)
    async with db.engine.connect() as conn:
        rows = await active_indexes(conn, kb_id)
    try:
        return {"items": [public_index(settings, row) for row in rows]}
    except ModelError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.post("/knowledge-bases/{kb_id}/vector-indexes/compatibility")
async def compatibility(kb_id: UUID, payload: IndexSelection, request: Request, settings: Config):
    require_console_origin(request, settings)
    db = get_database_manager()
    await require_vector_schema(db)
    try:
        snapshot = await model_for_index(db, settings, kb_id, payload, affected_operation="manual_index")
        return await check_compatibility(db, settings, kb_id, payload.run_id, snapshot)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/knowledge-bases/{kb_id}/vector-index-jobs", status_code=202)
async def create_index_job(
    kb_id: UUID,
    payload: IndexSelection,
    request: Request,
    response: Response,
    settings: Config,
    _task_access: TaskCenterAccess,
):
    require_console_origin(request, settings)
    db = get_database_manager()
    await require_vector_schema(db)
    try:
        snapshot = await model_for_index(db, settings, kb_id, payload, affected_operation="manual_index")
        inspected = await check_compatibility(db, settings, kb_id, payload.run_id, snapshot)
        if inspected["state"] == "kb_model_conflict":
            raise ValueError("INDEX_KB_MODEL_CONFLICT")
        if inspected["state"] == "rebuild_required" and payload.replaces_scope_id != inspected["index"]["vector_scope_id"]:
            raise ValueError("INDEX_EXPLICIT_REBUILD_REQUIRED")
        result = await submit_job(db, settings, kb_id=kb_id, run_id=payload.run_id,
                                  snapshot=snapshot, replaces_scope_id=payload.replaces_scope_id)
        if result["result"] == "ALREADY_INDEXED":
            response.status_code = 200
        return result
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/vector-index-jobs/{job_id}")
async def index_job(job_id: UUID, _task_access: TaskCenterAccess):
    db = get_database_manager()
    await require_vector_schema(db)
    job = await get_job(db, job_id)
    if job is None:
        raise HTTPException(404, "INDEX_JOB_NOT_FOUND")
    return job


@router.post("/vector-index-jobs/{job_id}/retry", status_code=202)
async def retry_index_job(
    job_id: UUID,
    request: Request,
    settings: Config,
    _task_access: TaskCenterAccess,
):
    require_console_origin(request, settings)
    db = get_database_manager()
    await require_vector_schema(db)
    try:
        return await retry_vector_index_job(db, settings, job_id)
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(422, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(404 if str(exc) == "INDEX_JOB_NOT_FOUND" else 409, str(exc)) from exc


@router.get("/knowledge-bases/{kb_id}/vector-index-jobs")
async def index_jobs(kb_id: UUID, _task_access: TaskCenterAccess):
    db = get_database_manager()
    await require_vector_schema(db)
    return {"items": await list_jobs(db, kb_id)}


def resolve_search_params(payload: SearchSelection, settings: Settings) -> dict:
    """Resolve query-level retrieval parameters from explicit overrides or unified config defaults.

    Safety bounds from retrieval config cannot be bypassed by request payloads.
    """
    explicit = payload.model_fields_set
    mode = payload.mode if "mode" in explicit else str(getattr(settings, "CDP_SEARCH_DEFAULT_MODE", "vector"))
    candidate_top_k = (
        payload.candidate_top_k
        if "candidate_top_k" in explicit
        else int(getattr(settings, "CDP_SEARCH_CANDIDATE_TOP_K", 10))
    )
    keyword_top_k = (
        payload.keyword_top_k
        if "keyword_top_k" in explicit
        else int(getattr(settings, "CDP_SEARCH_KEYWORD_TOP_K", 10))
    )
    final_top_k = (
        payload.final_top_k
        if "final_top_k" in explicit
        else int(getattr(settings, "CDP_SEARCH_FINAL_TOP_K", 5))
    )
    rrf_k = payload.rrf_k if "rrf_k" in explicit else int(getattr(settings, "CDP_RRF_K", 60))

    max_candidate = int(getattr(settings, "CDP_SEARCH_MAX_CANDIDATE_TOP_K", 50))
    max_keyword = int(getattr(settings, "CDP_SEARCH_MAX_KEYWORD_TOP_K", 50))
    max_final = int(getattr(settings, "CDP_SEARCH_MAX_FINAL_TOP_K", 20))
    max_query_chars = int(getattr(settings, "CDP_SEARCH_MAX_QUERY_CHARS", 8000))
    rrf_max_candidates = int(getattr(settings, "CDP_RRF_MAX_CANDIDATES", 50))
    rerank_max_candidates = min(int(getattr(settings, "CDP_RERANK_MAX_CANDIDATES", 50)), 50)

    if len(payload.query) > max_query_chars:
        raise HTTPException(422, f"SEARCH_QUERY_TOO_LONG:max={max_query_chars}")
    if candidate_top_k > max_candidate:
        raise HTTPException(422, f"SEARCH_CANDIDATE_TOP_K_EXCEEDS_MAX:{max_candidate}")
    if keyword_top_k > max_keyword:
        raise HTTPException(422, f"SEARCH_KEYWORD_TOP_K_EXCEEDS_MAX:{max_keyword}")
    if final_top_k > max_final:
        raise HTTPException(422, f"SEARCH_FINAL_TOP_K_EXCEEDS_MAX:{max_final}")
    if mode in {"vector", "hybrid"} and final_top_k > candidate_top_k:
        raise HTTPException(422, "SEARCH_FINAL_TOP_K_EXCEEDS_CANDIDATE_TOP_K")
    if mode in {"keyword", "hybrid"} and final_top_k > keyword_top_k:
        raise HTTPException(422, "SEARCH_FINAL_TOP_K_EXCEEDS_KEYWORD_TOP_K")

    return {
        "mode": mode,
        "candidate_top_k": candidate_top_k,
        "keyword_top_k": keyword_top_k,
        "final_top_k": final_top_k,
        "rrf_k": rrf_k,
        "max_candidate_top_k": max_candidate,
        "max_query_chars": max_query_chars,
        "rrf_max_candidates": rrf_max_candidates,
        "rerank_max_candidates": rerank_max_candidates,
    }


@router.post("/knowledge-bases/{kb_id}/search")
async def search(kb_id: UUID, payload: SearchSelection, request: Request, settings: Config):
    require_console_origin(request, settings)
    if bootstrap_store().managed:
        # This legacy endpoint queries V4 tables and cannot safely map its IDs
        # into V5 ResourcePredicates. V5 uses the scoped dense query boundary.
        raise HTTPException(403, "V5_AUTHORIZED_SEARCH_REQUIRED",
                            headers={"Cache-Control": "no-store"})
    params = resolve_search_params(payload, settings)
    db = get_database_manager()
    started = perf_counter()
    try:
        scope = await load_scope(
            db,
            kb_id,
            include_retrieval=True,
            max_ready_indexes=int(getattr(settings, "CDP_SEARCH_MAX_READY_INDEXES", 250)),
        )
        legacy = None
        bound = scope.get("model_config")
        if not bound and scope["config"]:
            legacy = legacy_model(settings)
            if (scope["config"]["model"], scope["config"]["dimension"]) != (legacy.model, legacy.dimension):
                raise ValueError("LEGACY_EMBEDDING_ORIGIN_UNKNOWN")
            bound = legacy.snapshot()
        if payload.embedding and (bound is None or
                                  (bound["provider"], bound["model"]) !=
                                  (payload.embedding.provider, payload.embedding.model)):
            raise ValueError("SEARCH_EMBEDDING_INDEX_MISMATCH")
        mode = params["mode"]
        if bootstrap_store().managed and mode != "keyword" and scope["index_count"] and not (bound or {}).get("registry_id"):
            raise HTTPException(503, "INFRASTRUCTURE_MODEL_PROVIDER_REQUIRED")
        ranker_result = await search_reranker(db, settings, payload, scope, bound, mode=mode)
        if isinstance(ranker_result, tuple):
            ranker, rerank_meta = ranker_result
        else:
            ranker = ranker_result
            rerank_meta = {
                "reranked": bool(ranker),
                "reranker_degraded": False,
                "reranker_status": "applied" if ranker else "off",
                "reranker_unavailable": None,
            }
        dense, keyword, timings = [], [], {}
        output = {"stage": "P5-03", "kb_id": str(kb_id), "ready_index_count": scope["index_count"],
                  "result": "SEARCHED" if scope["index_count"] else "NO_READY_INDEXES",
                  "write_actions_performed": False}
        if mode != "keyword":
            from app.services.model_calls import call_context
            async with operation(("milvus",), verify=True) as storage_settings:
                with call_context(manager=db, purpose="query_embedding", resource_id=kb_id,
                                  provider_id=(bound or {}).get("provider"),
                                  model_id=(bound or {}).get("registry_id")):
                    output = await retrieve(
                        db, kb_id=kb_id, query=payload.query, scope=scope,
                        top_k=params["candidate_top_k"] if ranker or mode == "hybrid" else params["final_top_k"],
                        max_top_k=params["max_candidate_top_k"],
                        max_query_chars=params["max_query_chars"],
                        embedding_base_url=legacy.endpoint if legacy else settings.LLAMA_SWAP_BASE_URL,
                        embedding_api_key=legacy.token.get_secret_value() if legacy else "",
                        milvus_uri=storage_settings.CDP_MILVUS_URI,
                        milvus_token=storage_settings.CDP_MILVUS_TOKEN.get_secret_value(),
                        timeout=float(getattr(settings, "CDP_EMBEDDING_TIMEOUT_SECONDS", 90.0)),
                        model_settings=settings,
                        affected_operation="vector_search" if mode == "vector" else "hybrid_search")
            timings.update(output.get("timings_ms", {}))
            dense = [{**item, "vector_rank": item["rank"], "vector_score": item["score"]} for item in output["matches"]]
        if mode != "vector" and scope["index_count"]:
            keyword_start = perf_counter()
            keyword = await keyword_search(db, kb_id, scope, payload.query, params["keyword_top_k"])
            timings["keyword"] = round((perf_counter() - keyword_start) * 1000, 2)
        if mode == "hybrid" and scope["index_count"]:
            fusion_start = perf_counter()
            matches = reciprocal_rank_fusion(
                dense, keyword, params["rrf_k"], limit=params["rrf_max_candidates"],
            )
            timings["fusion"] = round((perf_counter() - fusion_start) * 1000, 2)
        else:
            matches = keyword if mode == "keyword" else dense
        if ranker and matches:
            rank_start = perf_counter()
            rerank_pool = matches[:params["rerank_max_candidates"]]
            order = await rerank(
                ranker,
                payload.query,
                [item["text"] for item in rerank_pool],
                max_candidates=params["rerank_max_candidates"],
            )
            matches = rerank_pool
            timings["rerank"] = round((perf_counter() - rank_start) * 1000, 2)
        else:
            order = [(position, None) for position in range(len(matches))]
            if ranker and not matches:
                rerank_meta = {**rerank_meta, "reranked": False}
        output["matches"] = [
            {**matches[position], "rank": rank, "rerank_score": score}
            for rank, (position, score) in enumerate(order[:params["final_top_k"]], 1)
        ]
        timings["total"] = round((perf_counter() - started) * 1000, 2)
        return {**output, **rerank_meta, "top_k": params["final_top_k"], "mode": mode, "timings_ms": timings,
                "dense_candidate_count": len(dense), "keyword_candidate_count": len(keyword),
                "candidate_count": len(matches), "embedding_config": public_snapshot(bound),
                "reranker": public_snapshot(ranker.task_snapshot()) if ranker else None}
    except ModelUnavailableError as exc:
        raise HTTPException(exc.status, exc.to_detail()) from None
    except DirectoryError as exc:
        raise HTTPException(exc.status, str(exc)) from None
    except ModelError as exc:
        raise HTTPException(502, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
