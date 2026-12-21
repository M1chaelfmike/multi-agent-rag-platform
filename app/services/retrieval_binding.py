"""Per-knowledge-base retrieval selection and consistency rules."""
from sqlalchemy import text

from app.services.default_models import global_kb_default_ids_for_provider, resolve_global_default_kb_pair
from app.services.kb_embedding import read_binding, rebuild_pending, write_binding
from app.services.model_availability import ModelUnavailableError
from app.services.model_directory import DirectoryError, get_model, public_model, record_event, resolve_locked_model, select_business
from app.services.model_registry import ModelError, embedding_binding_snapshot, legacy_pair, public_snapshot


RETRIEVAL_PROVIDERS = {"local", "cloud"}


async def retrieval_schema_ready(conn) -> bool:
    return (await conn.execute(text("SELECT to_regclass('public.knowledge_base_reranker_bindings') IS NOT NULL"))).scalar_one()


async def lock_active_kb(conn, kb_id):
    status = (await conn.execute(text("SELECT status FROM knowledge_bases WHERE id=:kb FOR UPDATE"),
                                 {"kb": kb_id})).scalar_one_or_none()
    if status != "active":
        raise ValueError("KB_EMBEDDING_KB_NOT_ACTIVE")


def validate_provider(provider, ranker_provider=None):
    if provider not in RETRIEVAL_PROVIDERS:
        raise DirectoryError("RETRIEVAL_PROVIDER_UNSUPPORTED", 422)
    if ranker_provider is not None and ranker_provider not in RETRIEVAL_PROVIDERS:
        raise DirectoryError("RETRIEVAL_PROVIDER_UNSUPPORTED", 422)


async def read_reranker(conn, kb_id):
    return (await conn.execute(text("""SELECT model_id, version, source, created_at, updated_at
        FROM knowledge_base_reranker_bindings WHERE kb_id=:kb"""), {"kb": kb_id})).mappings().one_or_none()


async def reranker_state(conn, settings, binding):
    if binding is None:
        return None
    model = None
    if binding["model_id"] is not None:
        model = public_model(settings, await get_model(conn, binding["model_id"]))
    return {**binding, "model": model}


async def ensure_reranker_provider(conn, embedding, model_id):
    if model_id is not None:
        if not embedding:
            raise DirectoryError("KB_EMBEDDING_NOT_BOUND")
        row = await get_model(conn, model_id)
        if row["capability"] != "reranker":
            raise DirectoryError("MODEL_NOT_ALLOWED_FOR_PURPOSE", 422)
        validate_provider(embedding["provider"], row["provider_id"])


async def validate_current_reranker(conn, kb_id, embedding):
    if await retrieval_schema_ready(conn):
        validate_provider(embedding["provider"])
        current = await read_reranker(conn, kb_id)
        if current is not None:
            await ensure_reranker_provider(conn, embedding, current["model_id"])


async def choose_reranker(conn, settings, embedding, *, model_id=None, selection=None, lock=False,
                          allow_hidden=False, affected_operation=None):
    if not embedding:
        raise DirectoryError("KB_EMBEDDING_NOT_BOUND")
    if selection is not None:
        validate_provider(embedding["provider"], selection.provider)
    model = await select_business(
        conn,
        settings,
        "reranker",
        selection.provider if selection else embedding["provider"],
        selection.model if selection else None,
        model_id=model_id,
        lock=lock,
        allow_hidden=allow_hidden,
        affected_operation=affected_operation,
    )
    validate_provider(embedding["provider"], model.provider)
    return model


async def save_reranker(conn, kb_id, current, model_id, *, source):
    previous_id = current["model_id"] if current else None
    if current is not None and previous_id == model_id:
        return
    if current is None and model_id is None:
        return
    version = (await conn.execute(text("""INSERT INTO knowledge_base_reranker_bindings(kb_id,model_id,source)
        VALUES (:kb,:model,:source) ON CONFLICT(kb_id) DO UPDATE SET model_id=EXCLUDED.model_id,
        source=EXCLUDED.source, version=knowledge_base_reranker_bindings.version+1, updated_at=now()
        RETURNING version"""), {"kb": kb_id, "model": model_id, "source": source})).scalar_one()
    await record_event(conn, model_id or previous_id, f"knowledge-base:{source}", "kb_reranker_changed", details={
        "kb_id": str(kb_id), "previous_model_id": str(previous_id) if previous_id else None,
        "model_id": str(model_id) if model_id else None, "version": version, "source": source,
    })


async def change_reranker(conn, settings, kb_id, model_id, version):
    await lock_active_kb(conn, kb_id)
    if not await retrieval_schema_ready(conn):
        raise DirectoryError("KB_RETRIEVAL_MIGRATION_REQUIRED", 503)
    if await rebuild_pending(conn, kb_id):
        raise DirectoryError("KB_EMBEDDING_REBUILD_IN_PROGRESS")
    current = await read_reranker(conn, kb_id)
    if version != (current["version"] if current else 0):
        raise DirectoryError("KB_RERANKER_VERSION_MISMATCH", 412)
    if model_id is not None:
        embedding = await read_binding(conn, kb_id)
        await choose_reranker(conn, settings, embedding, model_id=model_id, lock=True)
        await resolve_locked_model(conn, settings, embedding, "embedding")
    await save_reranker(conn, kb_id, current, model_id, source="settings")
    return await reranker_state(conn, settings, await read_reranker(conn, kb_id))


async def choose_pair(conn, settings, embedding_id, reranker_id):
    """Prefer independently pinned defaults over legacy per-provider selections."""
    source = "selection" if embedding_id or reranker_id else "default"
    if source == "default":
        global_pair = await resolve_global_default_kb_pair(conn, settings, lock=True)
        if global_pair is not None:
            snapshot, ranker, _provider = global_pair
            return snapshot, ranker, "default"
    provider = settings.CDP_RETRIEVAL_DEFAULT_PROVIDER
    try:
        if embedding_id is None and reranker_id is not None:
            ranker = await select_business(conn, settings, "reranker", model_id=reranker_id, lock=True)
            provider = ranker.provider
            global_embed_id, _ = await global_kb_default_ids_for_provider(conn, provider)
            embedding_id = global_embed_id
        if embedding_id is None:
            validate_provider(provider)
        embedding = await select_business(conn, settings, "embedding", provider, model_id=embedding_id, lock=True)
        validate_provider(embedding.provider)
        snapshot = embedding_binding_snapshot(embedding)
        if reranker_id is None:
            _, global_ranker_id = await global_kb_default_ids_for_provider(conn, embedding.provider)
            reranker_id = global_ranker_id
            if reranker_id is None and await conn.scalar(text(
                "SELECT kb_reranker_explicit FROM system_default_models WHERE singleton"
            )):
                return snapshot, None, source
        try:
            ranker = await choose_reranker(conn, settings, snapshot, model_id=reranker_id, lock=True)
        except DirectoryError as error:
            if reranker_id is not None or str(error) != "MODEL_DEFAULT_REQUIRED":
                raise
            ranker = None
    except ModelError as exc:
        if source == "default":
            raise DirectoryError(f"KB_RETRIEVAL_DEFAULT_INVALID:{provider}:{exc}", 422) from None
        raise
    return snapshot, ranker, source


async def initialize_retrieval(conn, kb_id, pair):
    embedding, ranker, source = pair
    validate_provider(embedding["provider"], ranker.provider if ranker else None)
    await write_binding(conn, kb_id, embedding)
    await save_reranker(conn, kb_id, None, ranker.registry_id if ranker else None, source=source)


async def default_retrieval(conn, settings):
    provider = settings.CDP_RETRIEVAL_DEFAULT_PROVIDER
    search = {
        "default_mode": str(getattr(settings, "CDP_SEARCH_DEFAULT_MODE", "vector")),
        "candidate_top_k": int(getattr(settings, "CDP_SEARCH_CANDIDATE_TOP_K", 10)),
        "keyword_top_k": int(getattr(settings, "CDP_SEARCH_KEYWORD_TOP_K", 10)),
        "final_top_k": int(getattr(settings, "CDP_SEARCH_FINAL_TOP_K", 5)),
        "rrf_k": int(getattr(settings, "CDP_RRF_K", 60)),
        "max_candidate_top_k": int(getattr(settings, "CDP_SEARCH_MAX_CANDIDATE_TOP_K", 50)),
        "max_keyword_top_k": int(getattr(settings, "CDP_SEARCH_MAX_KEYWORD_TOP_K", 50)),
        "max_final_top_k": int(getattr(settings, "CDP_SEARCH_MAX_FINAL_TOP_K", 20)),
        "max_query_chars": int(getattr(settings, "CDP_SEARCH_MAX_QUERY_CHARS", 8000)),
        "rerank_max_candidates": min(int(getattr(settings, "CDP_RERANK_MAX_CANDIDATES", 50)), 50),
    }
    response = {"provider": provider, "embedding": None, "reranker": None, "error": None, "search": search}
    try:
        snapshot, ranker, _ = await choose_pair(conn, settings, None, None)
        return {
            **response,
            "provider": snapshot["provider"],
            "embedding": public_snapshot(snapshot),
            "reranker": public_snapshot(ranker.task_snapshot()) if ranker else None,
        }
    except DirectoryError as exc:
        return {**response, "error": str(exc)}


async def search_reranker(db, settings, payload, scope, embedding, *, mode: str = "vector"):
    """Preflight KB Embedding (for vector/hybrid) and Reranker before any provider call.

    Returns (model_or_None, status_metadata).
    - BM25 standalone (`mode == "keyword"`) never blocks on a disabled Embedding.
    - Existing bound default Rerankers remain usable when Hidden (enabled=True, visible=False).
    - Disabled Rerankers are never called: explicit rerank requests fail with structured
      ModelUnavailableError unless the caller opts into non-silent `allow_reranker_degradation=True`.
    - When base search runs without Reranker while the KB's bound default Reranker is disabled,
      metadata explicitly marks `reranker_degraded=True` so UI never hides degradation.
    """
    bound_reranker_id = scope.get("reranker_model_id")
    model_id = payload.reranker_model_id
    using_default = payload.rerank_mode == "default"
    if using_default:
        model_id = bound_reranker_id

    wants_rerank = model_id is not None or payload.reranker is not None
    if wants_rerank:
        if embedding is None:
            raise ValueError("SEARCH_RERANKER_REQUIRES_READY_INDEX")
        if payload.reranker and payload.rerank_mode is None and embedding.get("fingerprint_version") != 2:
            expected = legacy_pair(settings, embedding["provider"], embedding["model"])
            if payload.reranker.provider != embedding["provider"] or (expected and payload.reranker.model != expected):
                raise ValueError("SEARCH_RERANKER_PAIR_MISMATCH")

    needs_embedding_check = mode != "keyword" and embedding is not None
    needs_degradation_check = not wants_rerank and bound_reranker_id is not None and embedding is not None
    if not needs_embedding_check and not wants_rerank and not needs_degradation_check:
        return None, {
            "reranked": False,
            "reranker_degraded": False,
            "reranker_status": "off",
            "reranker_unavailable": None,
        }

    async with db.engine.connect() as conn:
        if needs_embedding_check:
            op = "vector_search" if mode == "vector" else "hybrid_search"
            await resolve_locked_model(conn, settings, embedding, "embedding", affected_operation=op)

        if not wants_rerank:
            if needs_degradation_check:
                try:
                    await choose_reranker(
                        conn, settings, embedding, model_id=bound_reranker_id,
                        allow_hidden=True, affected_operation="rerank",
                    )
                except ModelUnavailableError as exc:
                    return None, {
                        "reranked": False,
                        "reranker_degraded": True,
                        "reranker_status": "degraded_unavailable",
                        "reranker_unavailable": exc.to_detail(),
                    }
                except DirectoryError:
                    pass
            return None, {
                "reranked": False,
                "reranker_degraded": False,
                "reranker_status": "off",
                "reranker_unavailable": None,
            }

        try:
            ranker = await choose_reranker(
                conn,
                settings,
                embedding,
                model_id=model_id,
                selection=payload.reranker,
                allow_hidden=using_default,
                affected_operation="rerank",
            )
            return ranker, {
                "reranked": True,
                "reranker_degraded": False,
                "reranker_status": "applied",
                "reranker_unavailable": None,
            }
        except ModelUnavailableError as exc:
            if using_default and payload.allow_reranker_degradation:
                return None, {
                    "reranked": False,
                    "reranker_degraded": True,
                    "reranker_status": "degraded_unavailable",
                    "reranker_unavailable": exc.to_detail(),
                }
            raise
