"""Allowlist-based sanitized configuration summary and API/Worker drift diagnosis.

IMPORTANT:
    The shared_config_digest produced here is strictly a configuration consistency
    digest for comparing API and Worker process configurations. It is NOT a model
    identity fingerprint, embedding fingerprint, processing fingerprint, or
    ChunkBuild / Milvus collection identity.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from app.core.config_loader import (
    ConfigRole,
    LoadedConfigBundle,
    LoadedDatabaseBundle,
)
from app.core.config_schema import sanitize_url


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _project_providers_summary(bundle: LoadedConfigBundle) -> dict[str, Any]:
    projected: dict[str, Any] = {}
    if bundle.v4_config is not None:
        for pid, entry in sorted(bundle.v4_config.providers.providers.items()):
            status = bundle.provider_statuses[pid]
            item: dict[str, Any] = {
                "display_name": entry.display_name,
                "kind": entry.kind,
                "adapter": entry.adapter,
                "base_url": sanitize_url(entry.base_url),
                "enabled": entry.enabled,
                "available": status.available,
                "availability_reason": status.availability_reason,
                "auth_optional": entry.auth.optional,
                "credentials_configured": status.credentials_configured,
                "supported_capabilities": list(entry.supported_capabilities),
                "timeout": {
                    "chat_seconds": entry.timeout.chat_seconds,
                    "caption_seconds": entry.timeout.caption_seconds,
                    "embedding_seconds": entry.timeout.embedding_seconds,
                    "reranker_seconds": entry.timeout.reranker_seconds,
                },
                "retry": {
                    "chat_max_retries": entry.retry.chat_max_retries,
                    "caption_max_retries": entry.retry.caption_max_retries,
                    "embedding_max_retries": entry.retry.embedding_max_retries,
                    "reranker_max_retries": entry.retry.reranker_max_retries,
                },
                "concurrency": {
                    "registry_slots_per_process": entry.concurrency.registry_slots_per_process,
                    "caption_per_document": entry.concurrency.caption_per_document,
                },
            }
            if entry.retrieval_override is not None:
                item["retrieval_override"] = {
                    "base_url": sanitize_url(entry.retrieval_override.base_url),
                    "embedding_model": entry.retrieval_override.embedding_model,
                    "embedding_dim": entry.retrieval_override.embedding_dim,
                    "rerank_model": entry.retrieval_override.rerank_model,
                }
            projected[pid] = item
        return projected

    # Legacy Mode explicit allowlist projection
    settings = bundle.settings
    for pid, status in sorted(bundle.provider_statuses.items()):
        if pid == "local":
            endpoint = sanitize_url(settings.LLAMA_SWAP_BASE_URL)
        else:
            endpoint = sanitize_url(settings.VLM_API_BASE_URL)
        projected[pid] = {
            "display_name": status.display_name,
            "kind": status.kind,
            "adapter": status.adapter,
            "base_url": endpoint,
            "enabled": status.enabled,
            "available": status.available,
            "availability_reason": status.availability_reason,
            "auth_optional": status.auth_optional,
            "credentials_configured": status.credentials_configured,
            "supported_capabilities": list(status.supported_capabilities),
        }
    return projected


def _project_shared_config(bundle: LoadedConfigBundle) -> dict[str, Any]:
    """Explicit allowlist of non-secret business configuration shared by API and Worker."""
    settings = bundle.settings
    db = bundle.database_settings

    shared: dict[str, Any] = {
        "execution_mode": bundle.execution_mode,
        "storage": {
            "data_dir": str(settings.DATA_DIR),
        },
        "upload": {
            "max_files_per_batch": settings.MAX_FILES_PER_BATCH,
            "max_file_size_mb": settings.MAX_FILE_SIZE_MB,
            "read_chunk_bytes": settings.UPLOAD_READ_CHUNK_BYTES,
        },
        "pipeline": {
            "stage_timeout_seconds": settings.PIPELINE_STAGE_TIMEOUT_SECONDS,
        },
        "logging": {
            "level": settings.CDP_LOG_LEVEL,
            "format": settings.CDP_LOG_FORMAT,
        },
        "database": {
            "host": db.DATABASE_HOST,
            "port": db.DATABASE_PORT,
            "name": db.DATABASE_NAME,
            "user": db.DATABASE_USER,
            "ssl_mode": db.DATABASE_SSL_MODE or "default",
            "pool_size": db.DATABASE_POOL_SIZE,
            "max_overflow": db.DATABASE_MAX_OVERFLOW,
            "pool_timeout_seconds": db.DATABASE_POOL_TIMEOUT_SECONDS,
            "connect_timeout_seconds": db.DATABASE_CONNECT_TIMEOUT_SECONDS,
        },
        "minio": {
            "endpoint": settings.MINIO_ENDPOINT,
            "secure": settings.MINIO_SECURE,
            "bucket": settings.MINIO_BUCKET,
            "originals_bucket": settings.MINIO_ORIGINALS_BUCKET,
            "artifacts_bucket": settings.MINIO_ARTIFACTS_BUCKET,
            "public_base_url": sanitize_url(settings.MINIO_PUBLIC_BASE_URL),
        },
        "milvus": {
            "uri": sanitize_url(settings.CDP_MILVUS_URI),
            "timeout_seconds": settings.CDP_MILVUS_TIMEOUT_SECONDS,
            "trusted_http_hosts": sorted(bundle.trusted_http_hosts),
        },
        "mineru": {
            "api_base_url": sanitize_url(settings.MINERU_API_BASE_URL),
            "backend": settings.MINERU_BACKEND,
            "vlm_server_url": sanitize_url(settings.MINERU_VLM_SERVER_URL),
            "poll_interval_seconds": settings.MINERU_POLL_INTERVAL_SECONDS,
            "task_timeout_seconds": settings.MINERU_TASK_TIMEOUT_SECONDS,
            "max_concurrent": settings.MINERU_MAX_CONCURRENT,
            "http_timeout": {
                "connect_seconds": settings.MINERU_HTTP_CONNECT_TIMEOUT_SECONDS,
                "read_seconds": settings.MINERU_HTTP_READ_TIMEOUT_SECONDS,
                "write_seconds": settings.MINERU_HTTP_WRITE_TIMEOUT_SECONDS,
                "pool_seconds": settings.MINERU_HTTP_POOL_TIMEOUT_SECONDS,
            },
        },
        "caption_defaults": {
            "vlm_model": settings.VLM_MODEL,
            "local_vlm_model": settings.CDP_LOCAL_VLM_MODEL,
            "timeout_seconds": settings.VLM_TIMEOUT_SECONDS,
            "max_concurrency": settings.VLM_MAX_CONCURRENCY,
            "table_max_concurrency": settings.VLM_TABLE_MAX_CONCURRENCY,
            "runtime_max_concurrency_cap": settings.VLM_RUNTIME_MAX_CONCURRENCY_CAP,
            "max_retries": settings.VLM_MAX_RETRIES,
            "default_language": settings.VLM_CAPTION_LANGUAGE,
        },
        "chunking_defaults": {
            "version": settings.CHUNKER_VERSION,
            "max_chars": settings.CHUNK_MAX_CHARS,
            "min_chars": settings.CHUNK_MIN_CHARS,
        },
        "indexing_defaults": {
            "embedding_batch_size": settings.CDP_EMBEDDING_BATCH_SIZE,
            "embedding_timeout_seconds": settings.CDP_EMBEDDING_TIMEOUT_SECONDS,
            "embedding_max_retries": settings.CDP_EMBEDDING_MAX_RETRIES,
        },
        "retrieval_defaults": {
            "default_provider_id": settings.CDP_RETRIEVAL_DEFAULT_PROVIDER,
            "search": {
                "default_mode": settings.CDP_SEARCH_DEFAULT_MODE,
                "candidate_top_k": settings.CDP_SEARCH_CANDIDATE_TOP_K,
                "keyword_top_k": settings.CDP_SEARCH_KEYWORD_TOP_K,
                "final_top_k": settings.CDP_SEARCH_FINAL_TOP_K,
                "max_candidate_top_k": settings.CDP_SEARCH_MAX_CANDIDATE_TOP_K,
                "max_keyword_top_k": settings.CDP_SEARCH_MAX_KEYWORD_TOP_K,
                "max_final_top_k": settings.CDP_SEARCH_MAX_FINAL_TOP_K,
                "max_query_chars": settings.CDP_SEARCH_MAX_QUERY_CHARS,
                "max_ready_indexes": settings.CDP_SEARCH_MAX_READY_INDEXES,
            },
            "rrf": {
                "k": settings.CDP_RRF_K,
                "max_candidates": settings.CDP_RRF_MAX_CANDIDATES,
            },
            "reranker": {
                "enabled_by_default": (
                    bundle.v4_config.retrieval.reranker.enabled_by_default
                    if bundle.v4_config is not None
                    else False
                ),
                "max_candidates": settings.CDP_RERANK_MAX_CANDIDATES,
                "timeout_seconds": settings.CDP_RERANK_TIMEOUT_SECONDS,
            },
        },
        "providers": _project_providers_summary(bundle),
    }

    if bundle.v4_config is not None:
        ret = bundle.v4_config.retrieval
        shared["retrieval_defaults"]["profiles"] = {
            name: {"display_name": p.display_name, "provider_id": p.provider_id}
            for name, p in sorted(ret.profiles.items())
        }

    return shared


def _project_role_specific(
    bundle: LoadedConfigBundle,
    role: ConfigRole,
    role_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    settings = bundle.settings
    ctx = dict(role_context or {})
    if role == "api":
        return {
            "app_name": settings.APP_NAME,
            "host": settings.APP_HOST,
            "port": settings.APP_PORT,
            "asset_base_url": sanitize_url(settings.ASSET_BASE_URL),
        }
    if role == "worker":
        return {
            "worker_id": str(ctx["worker_id"]) if "worker_id" in ctx else None,
            "lease_seconds": ctx.get("lease_seconds", settings.WORKER_LEASE_SECONDS),
            "heartbeat_interval_seconds": ctx.get(
                "heartbeat_interval_seconds", settings.WORKER_HEARTBEAT_INTERVAL_SECONDS
            ),
            "poll_seconds": ctx.get("poll_seconds", settings.WORKER_POLL_SECONDS),
            "max_attempts": settings.WORKER_MAX_ATTEMPTS,
            "retry_delay_seconds": ctx.get("retry_delay_seconds", settings.WORKER_RETRY_DELAY_SECONDS),
            "recovery_batch_limit": ctx.get("recovery_batch_limit", settings.WORKER_RECOVERY_BATCH_LIMIT),
            "auto_index_retry_delay_seconds": settings.WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS,
            "shutdown_grace_seconds": settings.WORKER_SHUTDOWN_GRACE_SECONDS,
            "concurrency": settings.WORKER_CONCURRENCY,
        }
    if role == "alembic":
        return {"db_subdomain_only": True}
    return {
        "app_name": settings.APP_NAME,
        "host": settings.APP_HOST,
        "port": settings.APP_PORT,
        "asset_base_url": sanitize_url(settings.ASSET_BASE_URL),
    }


def _project_secrets_status(secret_statuses: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Allowlisted boolean/source-kind status only; NEVER includes secret values or hashes."""
    return {
        name: {
            "configured": status.configured,
            "source_kind": status.source_kind,
        }
        for name, status in sorted(secret_statuses.items())
    }


def build_config_summary(
    bundle: LoadedConfigBundle,
    *,
    role: ConfigRole = "general",
    role_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a sanitized, allowlist-projected configuration summary."""
    shared = _project_shared_config(bundle)
    digest_material = {
        "mode": bundle.mode,
        "schema_version": bundle.schema_version,
        "profile": bundle.profile,
        "shared": shared,
    }
    return {
        "mode": bundle.mode,
        "schema_version": bundle.schema_version,
        "profile": bundle.profile,
        "role": role,
        "sources": list(bundle.sources),
        "shared": shared,
        "role_specific": _project_role_specific(bundle, role, role_context=role_context),
        "secrets": _project_secrets_status(bundle.secret_statuses),
        "compatibility_warnings": list(bundle.compatibility_warnings),
        "shared_config_digest": _canonical_digest(digest_material),
    }


def build_database_config_summary(bundle: LoadedDatabaseBundle) -> dict[str, Any]:
    """Build a sanitized allowlist summary for DB-only processes such as Alembic."""
    db = bundle.database_settings
    shared_db = {
        "host": db.DATABASE_HOST,
        "port": db.DATABASE_PORT,
        "name": db.DATABASE_NAME,
        "user": db.DATABASE_USER,
        "ssl_mode": db.DATABASE_SSL_MODE or "default",
        "pool_size": db.DATABASE_POOL_SIZE,
        "max_overflow": db.DATABASE_MAX_OVERFLOW,
        "pool_timeout_seconds": db.DATABASE_POOL_TIMEOUT_SECONDS,
        "connect_timeout_seconds": db.DATABASE_CONNECT_TIMEOUT_SECONDS,
    }
    return {
        "mode": bundle.mode,
        "schema_version": bundle.schema_version,
        "profile": bundle.profile,
        "role": "alembic",
        "sources": list(bundle.sources),
        "database": shared_db,
        "secrets": _project_secrets_status(bundle.secret_statuses),
        "compatibility_warnings": list(bundle.compatibility_warnings),
        "db_config_digest": _canonical_digest({
            "mode": bundle.mode,
            "schema_version": bundle.schema_version,
            "profile": bundle.profile,
            "database": shared_db,
        }),
    }


def _diff_mappings(
    left: Any,
    right: Any,
    *,
    prefix: str = "",
    diffs: list[dict[str, Any]],
) -> None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left.keys()) | set(right.keys())):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left:
                diffs.append({"field": path, "api": None, "worker": right[key]})
            elif key not in right:
                diffs.append({"field": path, "api": left[key], "worker": None})
            else:
                _diff_mappings(left[key], right[key], prefix=path, diffs=diffs)
    elif left != right:
        diffs.append({"field": prefix or "<root>", "api": left, "worker": right})


def compare_config_summaries(
    api_summary: Mapping[str, Any],
    worker_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare API and Worker shared business configurations and diagnose drift."""
    diffs: list[dict[str, Any]] = []
    for top_field in ("mode", "schema_version", "profile"):
        if api_summary.get(top_field) != worker_summary.get(top_field):
            diffs.append({
                "field": top_field,
                "api": api_summary.get(top_field),
                "worker": worker_summary.get(top_field),
            })
    _diff_mappings(
        api_summary.get("shared", {}),
        worker_summary.get("shared", {}),
        prefix="shared",
        diffs=diffs,
    )
    api_digest = api_summary.get("shared_config_digest")
    worker_digest = worker_summary.get("shared_config_digest")
    return {
        "consistent": (api_digest == worker_digest) and not diffs,
        "api_digest": api_digest,
        "worker_digest": worker_digest,
        "drifted_fields": diffs,
    }
