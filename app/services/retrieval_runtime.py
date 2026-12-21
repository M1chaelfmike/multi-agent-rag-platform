"""Runtime transports for query embedding and optional reranking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import text

from app.schemas.dynamic_configuration import ConfigurationError
from app.services.model_calls import call_context
from app.services.provider_configuration import embedding_execution, execution_provider
from app.services.multi_implementation_retrieval import ConfiguredQueryEmbedding
from app.services.model_registry import Model, rerank


@dataclass(frozen=True)
class RerankerRuntimeInfo:
    model_id: UUID
    provider: str
    model: str
    display_name: str
    available: bool
    reason: str | None = None
    admitted: Model | None = None


async def _dynamic_siliconflow_settings():
    runtime = await execution_provider("cloud", "reranker")
    return runtime.endpoint, runtime.key.get_secret_value(), runtime.timeout


class ManagedQueryEmbedding(ConfiguredQueryEmbedding):
    async def embed(self, config, query):
        if config.provider == "cdp.local.mock":
            return await super().embed(config, query)
        from app.services.multi_implementation_retrieval import RetrievalUnavailable
        try:
            runtime = await embedding_execution(config)
        except ConfigurationError as error:
            raise RetrievalUnavailable(str(error), "Managed embedding unavailable") from None
        adapter = ConfiguredQueryEmbedding(
            siliconflow_api_key=runtime.key.get_secret_value(),
            siliconflow_transport=runtime.transport(),
            siliconflow_timeout=runtime.timeout,
        )
        with call_context(model_id=runtime.registry_model_id):
            return await adapter.embed(config, query)


async def default_query_embedding_transport() -> ConfiguredQueryEmbedding:
    return ManagedQueryEmbedding()


async def resolve_reranker_info(db) -> RerankerRuntimeInfo | None:
    rows = (await db.execute(text("""
        SELECT r.*
          FROM model_registry r JOIN model_identities i ON i.id=r.identity_id
         WHERE r.capability='reranker' AND r.enabled AND r.visible AND i.enabled AND i.visible
         ORDER BY r.is_default DESC,r.display_name,r.id
    """))).mappings().all()
    if not rows:
        return None
    try:
        defaults_row = (await db.execute(text(
            "SELECT kb_reranker_model_id,kb_reranker_explicit FROM system_default_models WHERE singleton"
        ))).mappings().one()
        explicit = defaults_row["kb_reranker_model_id"]
        if not explicit and defaults_row["kb_reranker_explicit"]:
            return None
    except Exception:
        return RerankerRuntimeInfo(rows[0]["id"], "", "", "", False, "RERANKER_DEFAULT_UNAVAILABLE")
    row = None
    if explicit is not None:
        row = next((item for item in rows if item["id"] == explicit), None)
    else:
        defaults = [item for item in rows if item["is_default"]]
        if len(defaults) == 1:
            row = defaults[0]
        elif len(rows) == 1:
            row = rows[0]
    if row is None:
        return None
    provider = str(row["provider_id"])
    model = str(row["api_model_name"])
    if provider == "local" or (provider == "cloud" and model == "Qwen/Qwen3-Reranker-8B"):
        from app.services.provider_configuration import provider_operation
        from app.services.model_directory import require_eligible
        from app.services.model_registry import ModelError
        try:
            async with provider_operation(db=db) as settings:
                admitted = require_eligible(settings, row)
        except (ConfigurationError, ModelError):
            return RerankerRuntimeInfo(row["id"], provider, model, row["display_name"], False,
                                       "RERANKER_VERIFICATION_REQUIRED")
        return RerankerRuntimeInfo(row["id"], provider, model, row["display_name"], True, admitted=admitted)
    return RerankerRuntimeInfo(row["id"], provider, model, row["display_name"], False,
                               "RERANKER_PROVIDER_UNSUPPORTED")


async def execute_rerank(
    info: RerankerRuntimeInfo | None,
    *,
    query: str,
    documents: list[str],
    transport=None,
) -> tuple[list[tuple[int, float | None]], dict[str, Any]]:
    """Apply one already-resolved reranker outside the database transaction."""
    if len(documents) <= 1:
        return (
            [(index, None) for index in range(len(documents))],
            {
                "reranked": False,
                "reranker_status": "not_needed",
                "reranker_model": info.display_name if info else None,
                "reranker_error": None,
            },
        )
    if info is None:
        return (
            [(index, None) for index in range(len(documents))],
            {
                "reranked": False,
                "reranker_status": "unavailable",
                "reranker_model": None,
                "reranker_error": "NO_RERANKER_CONFIGURED",
            },
        )
    from app.services.model_egress import require_target, restricted, DENIED
    if restricted():
        try:
            require_target(info.provider, info.admitted.endpoint if info.admitted else "")
        except ConfigurationError:
            return ([(index, None) for index in range(len(documents))],
                    dict(reranked=False, reranker_status="unavailable", reranker_model=info.display_name,
                         reranker_error=DENIED))
    if transport is not None:
        try:
            order = await transport(query, documents)
        except Exception as exc:
            return (
                [(index, None) for index in range(len(documents))],
                {
                    "reranked": False,
                    "reranker_status": "failed",
                    "reranker_model": info.display_name,
                    "reranker_error": type(exc).__name__,
                },
            )
        return order, {
            "reranked": True,
            "reranker_status": "applied",
            "reranker_model": info.display_name,
            "reranker_error": None,
        }
    if not info.available:
        return (
            [(index, None) for index in range(len(documents))],
            {
                "reranked": False,
                "reranker_status": "unavailable",
                "reranker_model": info.display_name,
                "reranker_error": info.reason,
            },
        )
    model = info.admitted
    if model is None:
        return ([(index, None) for index in range(len(documents))],
                dict(reranked=False, reranker_status="unavailable", reranker_model=info.display_name,
                     reranker_error="RERANKER_VERIFICATION_REQUIRED"))
    try:
        from app.services.provider_configuration import provider_operation

        async with provider_operation(fresh=True) as scoped:
            from app.services.model_registry import provider_model
            current = provider_model(scoped, model.provider, "reranker", model.model,
                                     registry_id=model.registry_id, metadata=model.metadata)
            if current != model:
                raise ConfigurationError("RERANKER_CONFIGURATION_CHANGED")
            order = await rerank(
                model, query, documents,
                timeout=min(model.timeout_seconds, 90.0),
                max_candidates=min(len(documents), 50),
            )
    except Exception as exc:
        return (
            [(index, None) for index in range(len(documents))],
            {
                "reranked": False,
                "reranker_status": "failed",
                "reranker_model": info.display_name,
                "reranker_error": str(exc) if isinstance(exc, ConfigurationError) else type(exc).__name__,
            },
        )
    return order, {
        "reranked": True,
        "reranker_status": "applied",
        "reranker_model": info.display_name,
        "reranker_error": None,
    }


async def optional_rerank(
    db,
    *,
    query: str,
    documents: list[str],
    transport=None,
) -> tuple[list[tuple[int, float | None]], dict[str, Any]]:
    """Resolve and apply the real reranker when configured."""
    info = await resolve_reranker_info(db)
    return await execute_rerank(
        info, query=query, documents=documents, transport=transport,
    )
