"""Unified V4 S1 configuration loader with Legacy/YAML dual-mode and secret management.

Legacy Mode (default when YAML config is not explicitly enabled):
    Preserves exact V3 Settings / DatabaseSettings loading semantics.

YAML Mode (enabled via CDP_CONFIG_DIR, CDP_CONFIG_PROFILE, CDP_CONFIG_MODE=yaml,
or explicit loader arguments):
    Precedence from lowest to highest:
      1. Typed Pydantic schema defaults
      2. Base YAML files under config root (infrastructure, providers, processing, retrieval)
      3. Optional deployment overlay YAML (environments/<profile>.yaml)
      4. Legacy V3 environment variable compatibility mappings
      5. Explicit V4 environment variables
      6. Explicit CLI / constructor / test overrides

Secrets:
    - Never stored as raw values in YAML.
    - Injected via environment variables, *_FILE secret files, or CDP_SECRETS_DIR.
    - Fail-closed on conflicting simultaneous explicit secret sources.
    - Never included in exceptions, logs, or summaries.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Literal, Mapping
import yaml

from dotenv import dotenv_values
from pydantic import SecretStr, ValidationError

from app.core.config_schema import (
    CONFIG_SCHEMA_VERSION,
    DatabaseSubdomainConfig,
    InfrastructureConfig,
    ProcessingConfig,
    ProvidersConfig,
    RetrievalConfig,
    V4Config,
    validate_profile_name,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ConfigMode = Literal["legacy", "yaml"]
ConfigRole = Literal["general", "api", "worker", "alembic"]

REQUIRED_YAML_DOMAINS: tuple[tuple[str, str], ...] = (
    ("infrastructure", "infrastructure.yaml"),
    ("providers", "providers.yaml"),
    ("processing", "processing.yaml"),
    ("retrieval", "retrieval.yaml"),
)

_BASE_PROFILE_ALIASES = {"", "native", "default", "base"}
_FORBIDDEN_RAW_SECRET_KEYS = frozenset({
    "password",
    "api_key",
    "secret_key",
    "access_key",
    "token",
    "dsn",
    "database_url",
    "vlm_api_key",
    "minio_access_key",
    "minio_secret_key",
    "database_password",
    "siliconflow_api_key",
    "deepseek_api_key",
})


class ConfigError(RuntimeError):
    """Base sanitized configuration error (never embeds raw secret values)."""


class ConfigLoadError(ConfigError):
    """Raised when configuration files, directories, profiles, or YAML parsing fail."""


class ConfigValidationError(ConfigError):
    """Raised when configuration schema, env type conversion, or role checks fail."""


class ConfigSecretConflictError(ConfigValidationError):
    """Raised when two or more explicit secret sources are simultaneously active."""


@dataclass(frozen=True)
class SecretStatus:
    logical_name: str
    configured: bool
    source_kind: Literal["env", "file", "secrets_dir", "override", "unset"]
    source_name: str


@dataclass(frozen=True)
class ProviderStatus:
    provider_id: str
    display_name: str
    kind: str
    adapter: str
    enabled: bool
    available: bool
    availability_reason: str | None
    auth_optional: bool
    credentials_configured: bool
    supported_capabilities: tuple[str, ...]


@dataclass(frozen=True)
class LoadedDatabaseBundle:
    mode: ConfigMode
    schema_version: str
    profile: str
    config_dir: Path | None
    sources: tuple[str, ...]
    field_sources: Mapping[str, str]
    secret_statuses: Mapping[str, SecretStatus]
    compatibility_warnings: tuple[str, ...]
    database_settings: Any  # DatabaseSettings
    subdomain_config: DatabaseSubdomainConfig | None = None


@dataclass(frozen=True)
class LoadedConfigBundle:
    mode: ConfigMode
    schema_version: str
    profile: str
    config_dir: Path | None
    sources: tuple[str, ...]
    field_sources: Mapping[str, str]
    secret_statuses: Mapping[str, SecretStatus]
    provider_statuses: Mapping[str, ProviderStatus]
    compatibility_warnings: tuple[str, ...]
    execution_mode: str
    trusted_http_hosts: tuple[str, ...]
    settings: Any  # Settings
    database_settings: Any  # DatabaseSettings
    v4_config: V4Config | None = None
    yaml_domains: Mapping[str, Any] = field(default_factory=dict)
    yaml_field_sources: Mapping[str, str] = field(default_factory=dict)


class _StrictSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys at any depth."""


def _construct_strict_mapping(loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            line = getattr(key_node.start_mark, "line", 0) + 1
            raise ConfigLoadError(f"YAML mapping keys must be strings (line {line})")
        if key in mapping:
            line = getattr(key_node.start_mark, "line", 0) + 1
            raise ConfigLoadError(f"Duplicate YAML key '{key}' at line {line}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_strict_mapping,
)


def _format_pydantic_error(exc: ValidationError, context: str) -> str:
    """Format ValidationError using only field paths and messages (never raw input values)."""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(segment) for segment in err.get("loc", ())) or "<root>"
        msg = str(err.get("msg", "validation failed"))
        parts.append(f"{loc}: {msg}")
    joined = "; ".join(parts) if parts else "validation failed"
    return f"Configuration validation failed ({context}): {joined}"


def _scan_forbidden_raw_secrets(data: Any, *, prefix: str = "", source_label: str = "") -> None:
    if not isinstance(data, dict):
        return
    for key, value in data.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if str(key).lower() in _FORBIDDEN_RAW_SECRET_KEYS:
            raise ConfigValidationError(
                f"Raw credential key '{dotted}' is forbidden in {source_label}; "
                "use a '*_secret_ref' field with environment or secret-file injection"
            )
        if isinstance(value, dict):
            _scan_forbidden_raw_secrets(value, prefix=dotted, source_label=source_label)
        elif isinstance(value, list):
            for idx, item in enumerate(value):
                if isinstance(item, dict):
                    _scan_forbidden_raw_secrets(item, prefix=f"{dotted}[{idx}]", source_label=source_label)


def load_yaml_mapping(path: Path, *, label: str) -> dict[str, Any]:
    """Load a YAML file safely; reject syntax errors, unsafe tags, duplicate keys, and non-mappings."""
    if not path.exists():
        raise ConfigLoadError(f"Required configuration file not found: {label}")
    if not path.is_file():
        raise ConfigLoadError(f"Configuration path is not a regular file: {label}")
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigLoadError(f"Unable to read configuration file '{label}': {type(exc).__name__}") from exc
    if not raw_text.strip():
        raise ConfigLoadError(f"Configuration file '{label}' is empty; expected a YAML mapping")
    try:
        parsed = yaml.load(raw_text, Loader=_StrictSafeLoader)
    except ConfigLoadError:
        raise
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        problem = getattr(exc, "problem", None) or type(exc).__name__
        raise ConfigLoadError(f"Invalid YAML in '{label}'{where}: {problem}") from exc
    if not isinstance(parsed, dict):
        raise ConfigLoadError(f"Configuration file '{label}' must have a YAML mapping at root")
    _scan_forbidden_raw_secrets(parsed, source_label=label)
    return parsed


def deep_merge(
    base: Mapping[str, Any],
    overlay: Mapping[str, Any],
    *,
    prefix: str = "",
    source_label: str = "",
    field_sources: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Deterministically deep-merge two YAML mappings.

    Rules:
      - dict + dict -> recursive deep merge preserving untouched sibling keys.
      - list -> atomic replacement (never implicitly appended).
      - scalar / None -> overlay replaces base.
      - dict vs non-dict mismatch -> fail closed with ConfigLoadError.
    """
    result: dict[str, Any] = copy.deepcopy(dict(base))
    for key, overlay_val in overlay.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if key in result:
            base_val = result[key]
            if isinstance(base_val, dict) and isinstance(overlay_val, dict):
                result[key] = deep_merge(
                    base_val,
                    overlay_val,
                    prefix=dotted,
                    source_label=source_label,
                    field_sources=field_sources,
                )
                continue
            if isinstance(base_val, dict) != isinstance(overlay_val, dict):
                raise ConfigLoadError(
                    f"Type mismatch merging '{dotted}': cannot combine "
                    f"{type(base_val).__name__} with {type(overlay_val).__name__}"
                )
        result[key] = copy.deepcopy(overlay_val)
        if field_sources is not None and source_label:
            _record_leaf_sources(overlay_val, dotted, source_label, field_sources)
    return result


def _record_leaf_sources(value: Any, prefix: str, source_label: str, field_sources: dict[str, str]) -> None:
    if isinstance(value, dict) and value:
        for k, v in value.items():
            _record_leaf_sources(v, f"{prefix}.{k}" if prefix else str(k), source_label, field_sources)
    else:
        field_sources[prefix] = source_label


def _set_nested(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cursor = target
    for key in path[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[path[-1]] = value


@dataclass(frozen=True)
class _EnvFieldSpec:
    domain: str
    yaml_path: tuple[str, ...]
    settings_field: str
    legacy_env: str
    new_env: str
    kind: Literal["str", "int", "float", "bool", "csv_list"]
    allow_empty: bool = False

    @property
    def dotted_path(self) -> str:
        return ".".join((self.domain, *self.yaml_path))


_DATABASE_ENV_SPECS: tuple[_EnvFieldSpec, ...] = (
    _EnvFieldSpec("infrastructure", ("database", "host"), "DATABASE_HOST", "DATABASE_HOST", "CDP_DATABASE_HOST", "str"),
    _EnvFieldSpec("infrastructure", ("database", "port"), "DATABASE_PORT", "DATABASE_PORT", "CDP_DATABASE_PORT", "int"),
    _EnvFieldSpec("infrastructure", ("database", "name"), "DATABASE_NAME", "DATABASE_NAME", "CDP_DATABASE_NAME", "str"),
    _EnvFieldSpec("infrastructure", ("database", "user"), "DATABASE_USER", "DATABASE_USER", "CDP_DATABASE_USER", "str"),
    _EnvFieldSpec("infrastructure", ("database", "ssl_mode"), "DATABASE_SSL_MODE", "DATABASE_SSL_MODE", "CDP_DATABASE_SSL_MODE", "str", allow_empty=True),
    _EnvFieldSpec("infrastructure", ("database", "pool", "size"), "DATABASE_POOL_SIZE", "DATABASE_POOL_SIZE", "CDP_DATABASE_POOL_SIZE", "int"),
    _EnvFieldSpec("infrastructure", ("database", "pool", "max_overflow"), "DATABASE_MAX_OVERFLOW", "DATABASE_MAX_OVERFLOW", "CDP_DATABASE_MAX_OVERFLOW", "int"),
    _EnvFieldSpec("infrastructure", ("database", "pool", "timeout_seconds"), "DATABASE_POOL_TIMEOUT_SECONDS", "DATABASE_POOL_TIMEOUT_SECONDS", "CDP_DATABASE_POOL_TIMEOUT_SECONDS", "int"),
    _EnvFieldSpec("infrastructure", ("database", "pool", "connect_timeout_seconds"), "DATABASE_CONNECT_TIMEOUT_SECONDS", "DATABASE_CONNECT_TIMEOUT_SECONDS", "CDP_DATABASE_CONNECT_TIMEOUT_SECONDS", "int"),
)

_FULL_ENV_SPECS: tuple[_EnvFieldSpec, ...] = _DATABASE_ENV_SPECS + (
    # API & Storage
    _EnvFieldSpec("infrastructure", ("api", "app_name"), "APP_NAME", "APP_NAME", "CDP_APP_NAME", "str"),
    _EnvFieldSpec("infrastructure", ("api", "host"), "APP_HOST", "APP_HOST", "CDP_APP_HOST", "str"),
    _EnvFieldSpec("infrastructure", ("api", "port"), "APP_PORT", "APP_PORT", "CDP_APP_PORT", "int"),
    _EnvFieldSpec("infrastructure", ("api", "asset_base_url"), "ASSET_BASE_URL", "ASSET_BASE_URL", "CDP_ASSET_BASE_URL", "str"),
    _EnvFieldSpec("infrastructure", ("storage", "data_dir"), "DATA_DIR", "DATA_DIR", "CDP_DATA_DIR", "str"),
    # MinIO
    _EnvFieldSpec("infrastructure", ("minio", "endpoint"), "MINIO_ENDPOINT", "MINIO_ENDPOINT", "CDP_MINIO_ENDPOINT", "str", allow_empty=True),
    _EnvFieldSpec("infrastructure", ("minio", "secure"), "MINIO_SECURE", "MINIO_SECURE", "CDP_MINIO_SECURE", "bool"),
    _EnvFieldSpec("infrastructure", ("minio", "bucket"), "MINIO_BUCKET", "MINIO_BUCKET", "CDP_MINIO_BUCKET", "str"),
    _EnvFieldSpec("infrastructure", ("minio", "originals_bucket"), "MINIO_ORIGINALS_BUCKET", "CDP_ORIGINALS_BUCKET", "CDP_MINIO_ORIGINALS_BUCKET", "str"),
    _EnvFieldSpec("infrastructure", ("minio", "artifacts_bucket"), "MINIO_ARTIFACTS_BUCKET", "CDP_ARTIFACTS_BUCKET", "CDP_MINIO_ARTIFACTS_BUCKET", "str"),
    _EnvFieldSpec("infrastructure", ("minio", "public_base_url"), "MINIO_PUBLIC_BASE_URL", "MINIO_PUBLIC_BASE_URL", "CDP_MINIO_PUBLIC_BASE_URL", "str", allow_empty=True),
    # Milvus
    _EnvFieldSpec("infrastructure", ("milvus", "uri"), "CDP_MILVUS_URI", "CDP_MILVUS_URI", "CDP_V4_MILVUS_URI", "str"),
    _EnvFieldSpec("infrastructure", ("milvus", "timeout_seconds"), "CDP_MILVUS_TIMEOUT_SECONDS", "CDP_MILVUS_TIMEOUT_SECONDS", "CDP_V4_MILVUS_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("infrastructure", ("milvus", "trusted_http_hosts"), "CDP_P5_TRUSTED_HTTP_HOSTS", "CDP_P5_TRUSTED_HTTP_HOSTS", "CDP_TRUSTED_HTTP_HOSTS", "csv_list", allow_empty=True),
    # MinerU infra
    _EnvFieldSpec("infrastructure", ("mineru", "api_base_url"), "MINERU_API_BASE_URL", "MINERU_API_BASE_URL", "CDP_MINERU_API_BASE_URL", "str"),
    _EnvFieldSpec("infrastructure", ("mineru", "vlm_server_url"), "MINERU_VLM_SERVER_URL", "MINERU_VLM_SERVER_URL", "CDP_MINERU_VLM_SERVER_URL", "str"),
    _EnvFieldSpec("infrastructure", ("mineru", "http_timeout", "connect_seconds"), "MINERU_HTTP_CONNECT_TIMEOUT_SECONDS", "MINERU_HTTP_CONNECT_TIMEOUT_SECONDS", "CDP_MINERU_HTTP_CONNECT_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("infrastructure", ("mineru", "http_timeout", "read_seconds"), "MINERU_HTTP_READ_TIMEOUT_SECONDS", "MINERU_HTTP_READ_TIMEOUT_SECONDS", "CDP_MINERU_HTTP_READ_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("infrastructure", ("mineru", "http_timeout", "write_seconds"), "MINERU_HTTP_WRITE_TIMEOUT_SECONDS", "MINERU_HTTP_WRITE_TIMEOUT_SECONDS", "CDP_MINERU_HTTP_WRITE_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("infrastructure", ("mineru", "http_timeout", "pool_seconds"), "MINERU_HTTP_POOL_TIMEOUT_SECONDS", "MINERU_HTTP_POOL_TIMEOUT_SECONDS", "CDP_MINERU_HTTP_POOL_TIMEOUT_SECONDS", "float"),
    # Logging
    _EnvFieldSpec("infrastructure", ("logging", "level"), "CDP_LOG_LEVEL", "LOG_LEVEL", "CDP_LOG_LEVEL", "str"),
    _EnvFieldSpec("infrastructure", ("logging", "format"), "CDP_LOG_FORMAT", "LOG_FORMAT", "CDP_LOG_FORMAT", "str"),
    # Processing
    _EnvFieldSpec("processing", ("execution_mode",), "CDP_P3_EXECUTION_MODE", "CDP_P3_EXECUTION_MODE", "CDP_EXECUTION_MODE", "str"),
    _EnvFieldSpec("processing", ("upload", "max_files_per_batch"), "MAX_FILES_PER_BATCH", "MAX_FILES_PER_BATCH", "CDP_MAX_FILES_PER_BATCH", "int"),
    _EnvFieldSpec("processing", ("upload", "max_file_size_mb"), "MAX_FILE_SIZE_MB", "MAX_FILE_SIZE_MB", "CDP_MAX_FILE_SIZE_MB", "int"),
    _EnvFieldSpec("processing", ("upload", "read_chunk_bytes"), "UPLOAD_READ_CHUNK_BYTES", "UPLOAD_READ_CHUNK_BYTES", "CDP_UPLOAD_READ_CHUNK_BYTES", "int"),
    _EnvFieldSpec("processing", ("pipeline", "stage_timeout_seconds"), "PIPELINE_STAGE_TIMEOUT_SECONDS", "PIPELINE_STAGE_TIMEOUT_SECONDS", "CDP_PIPELINE_STAGE_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("processing", ("mineru", "backend"), "MINERU_BACKEND", "MINERU_BACKEND", "CDP_MINERU_BACKEND", "str"),
    _EnvFieldSpec("processing", ("mineru", "poll_interval_seconds"), "MINERU_POLL_INTERVAL_SECONDS", "MINERU_POLL_INTERVAL_SECONDS", "CDP_MINERU_POLL_INTERVAL_SECONDS", "float"),
    _EnvFieldSpec("processing", ("mineru", "task_timeout_seconds"), "MINERU_TASK_TIMEOUT_SECONDS", "MINERU_TASK_TIMEOUT_SECONDS", "CDP_MINERU_TASK_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("processing", ("mineru", "max_concurrent"), "MINERU_MAX_CONCURRENT", "MINERU_MAX_CONCURRENT", "CDP_MINERU_MAX_CONCURRENT", "int"),
    _EnvFieldSpec("processing", ("worker", "lease_seconds"), "WORKER_LEASE_SECONDS", "WORKER_LEASE_SECONDS", "CDP_WORKER_LEASE_SECONDS", "int"),
    _EnvFieldSpec("processing", ("worker", "heartbeat_interval_seconds"), "WORKER_HEARTBEAT_INTERVAL_SECONDS", "WORKER_HEARTBEAT_INTERVAL_SECONDS", "CDP_WORKER_HEARTBEAT_INTERVAL_SECONDS", "float"),
    _EnvFieldSpec("processing", ("worker", "poll_seconds"), "WORKER_POLL_SECONDS", "WORKER_POLL_SECONDS", "CDP_WORKER_POLL_SECONDS", "float"),
    _EnvFieldSpec("processing", ("worker", "max_attempts"), "WORKER_MAX_ATTEMPTS", "WORKER_MAX_ATTEMPTS", "CDP_WORKER_MAX_ATTEMPTS", "int"),
    _EnvFieldSpec("processing", ("worker", "retry_delay_seconds"), "WORKER_RETRY_DELAY_SECONDS", "WORKER_RETRY_DELAY_SECONDS", "CDP_WORKER_RETRY_DELAY_SECONDS", "int"),
    _EnvFieldSpec("processing", ("worker", "recovery_batch_limit"), "WORKER_RECOVERY_BATCH_LIMIT", "WORKER_RECOVERY_BATCH_LIMIT", "CDP_WORKER_RECOVERY_BATCH_LIMIT", "int"),
    _EnvFieldSpec("processing", ("worker", "auto_index_retry_delay_seconds"), "WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS", "WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS", "CDP_WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS", "int"),
    _EnvFieldSpec("processing", ("worker", "shutdown_grace_seconds"), "WORKER_SHUTDOWN_GRACE_SECONDS", "WORKER_SHUTDOWN_GRACE_SECONDS", "CDP_WORKER_SHUTDOWN_GRACE_SECONDS", "int"),
    _EnvFieldSpec("processing", ("worker", "concurrency"), "WORKER_CONCURRENCY", "WORKER_CONCURRENCY", "CDP_WORKER_CONCURRENCY", "int"),
    _EnvFieldSpec("processing", ("caption", "timeout_seconds"), "VLM_TIMEOUT_SECONDS", "VLM_TIMEOUT_SECONDS", "CDP_VLM_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("processing", ("caption", "max_concurrency"), "VLM_MAX_CONCURRENCY", "VLM_MAX_CONCURRENCY", "CDP_VLM_MAX_CONCURRENCY", "int"),
    _EnvFieldSpec("processing", ("caption", "table_max_concurrency"), "VLM_TABLE_MAX_CONCURRENCY", "VLM_TABLE_MAX_CONCURRENCY", "CDP_VLM_TABLE_MAX_CONCURRENCY", "int"),
    _EnvFieldSpec("processing", ("caption", "runtime_max_concurrency_cap"), "VLM_RUNTIME_MAX_CONCURRENCY_CAP", "VLM_RUNTIME_MAX_CONCURRENCY_CAP", "CDP_VLM_RUNTIME_MAX_CONCURRENCY_CAP", "int"),
    _EnvFieldSpec("processing", ("caption", "max_retries"), "VLM_MAX_RETRIES", "VLM_MAX_RETRIES", "CDP_VLM_MAX_RETRIES", "int"),
    _EnvFieldSpec("processing", ("caption", "default_language"), "VLM_CAPTION_LANGUAGE", "VLM_CAPTION_LANGUAGE", "CDP_VLM_CAPTION_LANGUAGE", "str"),
    _EnvFieldSpec("processing", ("chunking", "version"), "CHUNKER_VERSION", "CHUNKER_VERSION", "CDP_CHUNKER_VERSION", "str"),
    _EnvFieldSpec("processing", ("chunking", "max_chars"), "CHUNK_MAX_CHARS", "CHUNK_MAX_CHARS", "CDP_CHUNK_MAX_CHARS", "int"),
    _EnvFieldSpec("processing", ("chunking", "min_chars"), "CHUNK_MIN_CHARS", "CHUNK_MIN_CHARS", "CDP_CHUNK_MIN_CHARS", "int"),
    # Providers
    _EnvFieldSpec("providers", ("providers", "local", "base_url"), "LLAMA_SWAP_BASE_URL", "LLAMA_SWAP_BASE_URL", "CDP_LOCAL_BASE_URL", "str"),
    _EnvFieldSpec("providers", ("providers", "local", "legacy_defaults", "vlm_model"), "CDP_LOCAL_VLM_MODEL", "CDP_LOCAL_VLM_MODEL", "CDP_V4_LOCAL_VLM_MODEL", "str"),
    _EnvFieldSpec("providers", ("providers", "local", "legacy_defaults", "embedding_model"), "EMBEDDING_MODEL", "EMBEDDING_MODEL", "CDP_LOCAL_EMBEDDING_MODEL", "str"),
    _EnvFieldSpec("providers", ("providers", "local", "legacy_defaults", "rerank_model"), "RERANK_MODEL", "RERANK_MODEL", "CDP_LOCAL_RERANK_MODEL", "str"),
    _EnvFieldSpec("providers", ("providers", "cloud", "base_url"), "VLM_API_BASE_URL", "VLM_API_BASE_URL", "CDP_CLOUD_BASE_URL", "str"),
    _EnvFieldSpec("providers", ("providers", "cloud", "legacy_defaults", "vlm_model"), "VLM_MODEL", "VLM_MODEL", "CDP_CLOUD_VLM_MODEL", "str"),
    _EnvFieldSpec("providers", ("providers", "cloud", "retrieval_override", "base_url"), "CDP_CLOUD_RETRIEVAL_URL", "CDP_CLOUD_RETRIEVAL_URL", "CDP_V4_CLOUD_RETRIEVAL_URL", "str", allow_empty=True),
    _EnvFieldSpec("providers", ("providers", "cloud", "retrieval_override", "embedding_model"), "CDP_CLOUD_EMBEDDING_MODEL", "CDP_CLOUD_EMBEDDING_MODEL", "CDP_V4_CLOUD_EMBEDDING_MODEL", "str"),
    _EnvFieldSpec("providers", ("providers", "cloud", "retrieval_override", "embedding_dim"), "CDP_CLOUD_EMBEDDING_DIM", "CDP_CLOUD_EMBEDDING_DIM", "CDP_V4_CLOUD_EMBEDDING_DIM", "int"),
    _EnvFieldSpec("providers", ("providers", "cloud", "retrieval_override", "rerank_model"), "CDP_CLOUD_RERANK_MODEL", "CDP_CLOUD_RERANK_MODEL", "CDP_V4_CLOUD_RERANK_MODEL", "str"),
    # Retrieval
    _EnvFieldSpec("retrieval", ("default_provider_id",), "CDP_RETRIEVAL_DEFAULT_PROVIDER", "CDP_RETRIEVAL_DEFAULT_PROVIDER", "CDP_V4_RETRIEVAL_DEFAULT_PROVIDER", "str"),
    _EnvFieldSpec("retrieval", ("embedding", "batch_size"), "CDP_EMBEDDING_BATCH_SIZE", "CDP_EMBEDDING_BATCH_SIZE", "CDP_V4_EMBEDDING_BATCH_SIZE", "int"),
    _EnvFieldSpec("retrieval", ("embedding", "timeout_seconds"), "CDP_EMBEDDING_TIMEOUT_SECONDS", "CDP_EMBEDDING_TIMEOUT_SECONDS", "CDP_V4_EMBEDDING_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("retrieval", ("embedding", "max_retries"), "CDP_EMBEDDING_MAX_RETRIES", "CDP_EMBEDDING_MAX_RETRIES", "CDP_V4_EMBEDDING_MAX_RETRIES", "int"),
    _EnvFieldSpec("retrieval", ("rrf", "k"), "CDP_RRF_K", "CDP_RRF_K", "CDP_V4_RRF_K", "int"),
    _EnvFieldSpec("retrieval", ("rrf", "max_candidates"), "CDP_RRF_MAX_CANDIDATES", "CDP_RRF_MAX_CANDIDATES", "CDP_V4_RRF_MAX_CANDIDATES", "int"),
    _EnvFieldSpec("retrieval", ("reranker", "max_candidates"), "CDP_RERANK_MAX_CANDIDATES", "CDP_RERANK_MAX_CANDIDATES", "CDP_V4_RERANK_MAX_CANDIDATES", "int"),
    _EnvFieldSpec("retrieval", ("reranker", "timeout_seconds"), "CDP_RERANK_TIMEOUT_SECONDS", "CDP_RERANK_TIMEOUT_SECONDS", "CDP_V4_RERANK_TIMEOUT_SECONDS", "float"),
    _EnvFieldSpec("retrieval", ("search", "default_mode"), "CDP_SEARCH_DEFAULT_MODE", "CDP_SEARCH_DEFAULT_MODE", "CDP_V4_SEARCH_DEFAULT_MODE", "str"),
    _EnvFieldSpec("retrieval", ("search", "candidate_top_k"), "CDP_SEARCH_CANDIDATE_TOP_K", "CDP_SEARCH_CANDIDATE_TOP_K", "CDP_V4_SEARCH_CANDIDATE_TOP_K", "int"),
    _EnvFieldSpec("retrieval", ("search", "keyword_top_k"), "CDP_SEARCH_KEYWORD_TOP_K", "CDP_SEARCH_KEYWORD_TOP_K", "CDP_V4_SEARCH_KEYWORD_TOP_K", "int"),
    _EnvFieldSpec("retrieval", ("search", "final_top_k"), "CDP_SEARCH_FINAL_TOP_K", "CDP_SEARCH_FINAL_TOP_K", "CDP_V4_SEARCH_FINAL_TOP_K", "int"),
    _EnvFieldSpec("retrieval", ("search", "max_candidate_top_k"), "CDP_SEARCH_MAX_CANDIDATE_TOP_K", "CDP_SEARCH_MAX_CANDIDATE_TOP_K", "CDP_V4_SEARCH_MAX_CANDIDATE_TOP_K", "int"),
    _EnvFieldSpec("retrieval", ("search", "max_keyword_top_k"), "CDP_SEARCH_MAX_KEYWORD_TOP_K", "CDP_SEARCH_MAX_KEYWORD_TOP_K", "CDP_V4_SEARCH_MAX_KEYWORD_TOP_K", "int"),
    _EnvFieldSpec("retrieval", ("search", "max_final_top_k"), "CDP_SEARCH_MAX_FINAL_TOP_K", "CDP_SEARCH_MAX_FINAL_TOP_K", "CDP_V4_SEARCH_MAX_FINAL_TOP_K", "int"),
    _EnvFieldSpec("retrieval", ("search", "max_query_chars"), "CDP_SEARCH_MAX_QUERY_CHARS", "CDP_SEARCH_MAX_QUERY_CHARS", "CDP_V4_SEARCH_MAX_QUERY_CHARS", "int"),
    _EnvFieldSpec("retrieval", ("search", "max_ready_indexes"), "CDP_SEARCH_MAX_READY_INDEXES", "CDP_SEARCH_MAX_READY_INDEXES", "CDP_V4_SEARCH_MAX_READY_INDEXES", "int"),
)

_SPEC_BY_SETTINGS_FIELD: dict[str, _EnvFieldSpec] = {spec.settings_field: spec for spec in _FULL_ENV_SPECS}
_SPEC_BY_DOTTED_PATH: dict[str, _EnvFieldSpec] = {spec.dotted_path: spec for spec in _FULL_ENV_SPECS}

_SECRET_SETTINGS_FIELD_TO_LOGICAL: dict[str, str] = {
    "DATABASE_PASSWORD": "infrastructure.database.password",
    "MINIO_ACCESS_KEY": "infrastructure.minio.access_key",
    "MINIO_SECRET_KEY": "infrastructure.minio.secret_key",
    "CDP_MILVUS_TOKEN": "infrastructure.milvus.token",
    "VLM_API_KEY": "providers.cloud.auth",
    "SILICONFLOW_API_KEY": "providers.cloud.auth",
    "CDP_CLOUD_RETRIEVAL_API_KEY": "providers.cloud.retrieval_override.auth",
    "CDP_LOCAL_MODEL_API_KEY": "providers.local.auth",
    "CDP_EMBEDDING_API_KEY": "providers.local.embedding_auth",
    "DEEPSEEK_API_KEY": "providers.deepseek.auth",
}


def _convert_env_value(raw: str, spec: _EnvFieldSpec, env_name: str) -> Any:
    if spec.kind == "str":
        return raw.strip()
    if spec.kind == "int":
        cleaned = raw.strip()
        try:
            return int(cleaned)
        except ValueError as exc:
            raise ConfigValidationError(
                f"Invalid integer value for environment variable '{env_name}' ({spec.dotted_path})"
            ) from exc
    if spec.kind == "float":
        cleaned = raw.strip()
        try:
            return float(cleaned)
        except ValueError as exc:
            raise ConfigValidationError(
                f"Invalid float value for environment variable '{env_name}' ({spec.dotted_path})"
            ) from exc
    if spec.kind == "bool":
        cleaned = raw.strip().lower()
        if cleaned in {"1", "true", "yes", "on"}:
            return True
        if cleaned in {"0", "false", "no", "off"}:
            return False
        raise ConfigValidationError(
            f"Invalid boolean value for environment variable '{env_name}' ({spec.dotted_path})"
        )
    if spec.kind == "csv_list":
        cleaned = raw.strip()
        if not cleaned:
            return []
        return [item.strip() for item in cleaned.split(",") if item.strip()]
    raise ConfigValidationError(f"Unsupported env conversion kind '{spec.kind}' for '{env_name}'")


def _resolve_path_from_project_root(raw_path: str | Path) -> Path:
    candidate = Path(raw_path)
    # Preserve POSIX-rooted paths (e.g. '/app/data') even when loaded on Windows,
    # matching V3 Pydantic Path parsing semantics.
    if candidate.is_absolute() or (isinstance(raw_path, str) and raw_path.startswith("/")):
        return candidate
    return PROJECT_ROOT / candidate


def _load_optional_dotenv(
    env_file: str | Path | None,
    environ: Mapping[str, str],
) -> tuple[dict[str, str], str | None]:
    explicit = env_file if env_file is not None else environ.get("CDP_ENV_FILE", "").strip()
    if not explicit:
        return {}, None
    resolved = _resolve_path_from_project_root(explicit)
    if not resolved.exists() or not resolved.is_file():
        raise ConfigLoadError(f"Explicit env file not found: {resolved.name}")
    try:
        values = dotenv_values(resolved, encoding="utf-8")
    except OSError as exc:
        raise ConfigLoadError(f"Unable to read env file '{resolved.name}': {type(exc).__name__}") from exc
    cleaned = {k: v for k, v in values.items() if isinstance(k, str) and v is not None}
    return cleaned, f"dotenv:{resolved.name}"


def _lookup_env(
    name: str,
    environ: Mapping[str, str],
    dotenv_map: Mapping[str, str],
) -> str | None:
    if name in environ:
        return environ[name]
    if name in dotenv_map:
        return dotenv_map[name]
    return None


def _resolve_secrets_dir(secrets_dir: str | Path | None, environ: Mapping[str, str]) -> Path | None:
    raw = secrets_dir if secrets_dir is not None else environ.get("CDP_SECRETS_DIR", "").strip()
    if not raw:
        return None
    resolved = _resolve_path_from_project_root(raw)
    if not resolved.exists() or not resolved.is_dir():
        raise ConfigLoadError(f"Configured CDP_SECRETS_DIR does not exist or is not a directory")
    return resolved


def _read_secret_file(path: Path, *, source_label: str, logical_name: str) -> str:
    if not path.exists() or not path.is_file():
        raise ConfigLoadError(
            f"Secret file referenced by '{source_label}' for '{logical_name}' does not exist or is not a file"
        )
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigLoadError(
            f"Unable to read secret file referenced by '{source_label}' for '{logical_name}': {type(exc).__name__}"
        ) from exc
    cleaned = raw.rstrip("\r\n")
    if not cleaned.strip():
        raise ConfigValidationError(
            f"Secret file referenced by '{source_label}' for '{logical_name}' is empty"
        )
    return cleaned


def _resolve_logical_secret(
    *,
    logical_name: str,
    primary_ref: str,
    legacy_ref: str = "",
    environ: Mapping[str, str],
    dotenv_map: Mapping[str, str],
    secrets_dir: Path | None,
    override_value: SecretStr | str | None = None,
    warnings: list[str],
) -> tuple[SecretStr, SecretStatus]:
    if override_value is not None:
        raw = override_value.get_secret_value() if isinstance(override_value, SecretStr) else str(override_value)
        secret = SecretStr(raw)
        return secret, SecretStatus(
            logical_name=logical_name,
            configured=bool(raw.strip()),
            source_kind="override" if raw.strip() else "unset",
            source_name="override",
        )

    candidate_refs: list[tuple[str, bool]] = []
    if primary_ref:
        candidate_refs.append((primary_ref, False))
    if legacy_ref and legacy_ref != primary_ref:
        candidate_refs.append((legacy_ref, True))

    # Collect all explicitly populated sources. Two or more active sources ALWAYS fail closed.
    active: list[tuple[str, Literal["env", "file", "secrets_dir"], str, bool, str]] = []
    for ref, is_legacy in candidate_refs:
        direct_val = _lookup_env(ref, environ, dotenv_map)
        if direct_val is not None and direct_val.strip():
            active.append((f"env:{ref}", "env", ref, is_legacy, direct_val))

        file_env_name = f"{ref}_FILE"
        file_path_raw = _lookup_env(file_env_name, environ, dotenv_map)
        if file_path_raw is not None and file_path_raw.strip():
            file_path = _resolve_path_from_project_root(file_path_raw.strip())
            file_val = _read_secret_file(file_path, source_label=file_env_name, logical_name=logical_name)
            active.append((f"file:{file_env_name}", "file", file_env_name, is_legacy, file_val))

        if secrets_dir is not None:
            secret_file = secrets_dir / ref
            if secret_file.exists():
                dir_val = _read_secret_file(
                    secret_file,
                    source_label=f"secrets_dir:{ref}",
                    logical_name=logical_name,
                )
                active.append((f"secrets_dir:{ref}", "secrets_dir", ref, is_legacy, dir_val))

    if len(active) > 1:
        labels = ", ".join(item[0] for item in active)
        raise ConfigSecretConflictError(
            f"Conflicting secret sources for '{logical_name}': {labels}"
        )

    if len(active) == 1:
        _, source_kind, source_name, is_legacy, value = active[0]
        if is_legacy and primary_ref:
            warnings.append(
                f"Using legacy secret source '{source_name}' for '{logical_name}'; "
                f"prefer '{primary_ref}'."
            )
        return SecretStr(value), SecretStatus(
            logical_name=logical_name,
            configured=True,
            source_kind=source_kind,
            source_name=source_name,
        )

    return SecretStr(""), SecretStatus(
        logical_name=logical_name,
        configured=False,
        source_kind="unset",
        source_name=primary_ref or legacy_ref or "",
    )


def load_model_admin_token() -> SecretStr:
    token, _ = _resolve_logical_secret(
        logical_name="model_admin", primary_ref="CDP_MODEL_ADMIN_TOKEN", environ=os.environ,
        dotenv_map={}, secrets_dir=_resolve_secrets_dir(None, os.environ), warnings=[],
    )
    return token


def resolve_config_mode(
    *,
    mode: str | None = None,
    config_dir: str | Path | None = None,
    profile: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> tuple[ConfigMode, Path | None, str, list[str]]:
    """Determine Legacy vs YAML mode, config directory, and profile (CWD-independent)."""
    env = os.environ if environ is None else environ
    warnings: list[str] = []

    raw_mode = (mode if mode is not None else env.get("CDP_CONFIG_MODE", "")).strip().lower()
    raw_dir = str(config_dir).strip() if config_dir is not None else env.get("CDP_CONFIG_DIR", "").strip()
    raw_profile = (profile if profile is not None else env.get("CDP_CONFIG_PROFILE", "")).strip()

    if raw_mode and raw_mode not in {"legacy", "yaml"}:
        raise ConfigValidationError("CDP_CONFIG_MODE must be 'legacy' or 'yaml'")

    if raw_mode == "legacy":
        if raw_dir or raw_profile:
            warnings.append(
                "CDP_CONFIG_MODE is explicitly set to 'legacy'; ignoring CDP_CONFIG_DIR / CDP_CONFIG_PROFILE."
            )
        return "legacy", None, "legacy", warnings

    yaml_requested = raw_mode == "yaml" or bool(raw_dir) or bool(raw_profile)
    if not yaml_requested:
        return "legacy", None, "legacy", warnings

    try:
        normalized_profile = validate_profile_name(raw_profile)
    except ValueError as exc:
        raise ConfigValidationError(str(exc)) from exc

    resolved_dir = _resolve_path_from_project_root(raw_dir) if raw_dir else (PROJECT_ROOT / "config")
    if not resolved_dir.exists():
        raise ConfigLoadError(f"Configuration directory does not exist: {resolved_dir}")
    if not resolved_dir.is_dir():
        raise ConfigLoadError(f"Configuration path is not a directory: {resolved_dir}")
    try:
        # Verify directory readability up front.
        next(resolved_dir.iterdir(), None)
    except OSError as exc:
        raise ConfigLoadError(
            f"Configuration directory is not readable: {resolved_dir} ({type(exc).__name__})"
        ) from exc

    effective_profile = "native" if normalized_profile in _BASE_PROFILE_ALIASES else normalized_profile
    return "yaml", resolved_dir, effective_profile, warnings


def is_yaml_mode_enabled(environ: Mapping[str, str] | None = None) -> bool:
    mode, _, _, _ = resolve_config_mode(environ=environ)
    return mode == "yaml"


def _load_profile_overlay(config_dir: Path, profile: str) -> tuple[dict[str, Any] | None, str | None]:
    if profile in _BASE_PROFILE_ALIASES:
        return None, None
    env_dir = (config_dir / "environments").resolve()
    overlay_path = (env_dir / f"{profile}.yaml").resolve()
    if not overlay_path.is_relative_to(env_dir):
        raise ConfigLoadError(f"Unsafe deployment profile path for profile '{profile}'")
    label = f"environments/{profile}.yaml"
    data = load_yaml_mapping(overlay_path, label=label)
    allowed_top = {"schema_version", "infrastructure", "providers", "processing", "retrieval"}
    unknown = sorted(set(data.keys()) - allowed_top)
    if unknown:
        raise ConfigValidationError(
            f"Unknown top-level keys in '{label}': {', '.join(unknown)}"
        )
    return data, f"yaml:{label}"


def _apply_env_specs(
    domain_dicts: dict[str, dict[str, Any]],
    specs: tuple[_EnvFieldSpec, ...],
    *,
    environ: Mapping[str, str],
    dotenv_map: Mapping[str, str],
    field_sources: dict[str, str],
    warnings: list[str],
) -> None:
    for spec in specs:
        if spec.domain not in domain_dicts:
            continue
        legacy_raw = _lookup_env(spec.legacy_env, environ, dotenv_map)
        new_raw = _lookup_env(spec.new_env, environ, dotenv_map)

        # Ignore empty strings on fields where blank does not override YAML,
        # except when allow_empty=True (e.g. MINIO_PUBLIC_BASE_URL="", CDP_CLOUD_RETRIEVAL_URL="").
        if legacy_raw is not None and legacy_raw == "" and not spec.allow_empty and spec.kind in {"int", "float", "bool"}:
            raise ConfigValidationError(
                f"Environment variable '{spec.legacy_env}' ({spec.dotted_path}) cannot be empty"
            )
        if new_raw is not None and new_raw == "" and not spec.allow_empty and spec.kind in {"int", "float", "bool"}:
            raise ConfigValidationError(
                f"Environment variable '{spec.new_env}' ({spec.dotted_path}) cannot be empty"
            )

        if legacy_raw is not None and new_raw is not None:
            warnings.append(
                f"Both legacy env '{spec.legacy_env}' and new env '{spec.new_env}' "
                f"are set for '{spec.dotted_path}'; using '{spec.new_env}'."
            )
            converted = _convert_env_value(new_raw, spec, spec.new_env)
            _set_nested(domain_dicts[spec.domain], spec.yaml_path, converted)
            field_sources[spec.dotted_path] = f"env:{spec.new_env}"
        elif new_raw is not None:
            converted = _convert_env_value(new_raw, spec, spec.new_env)
            _set_nested(domain_dicts[spec.domain], spec.yaml_path, converted)
            field_sources[spec.dotted_path] = f"env:{spec.new_env}"
        elif legacy_raw is not None:
            converted = _convert_env_value(legacy_raw, spec, spec.legacy_env)
            _set_nested(domain_dicts[spec.domain], spec.yaml_path, converted)
            field_sources[spec.dotted_path] = f"legacy_env:{spec.legacy_env}"


def _extract_secret_overrides(overrides: Mapping[str, Any] | None) -> tuple[dict[str, SecretStr | str], dict[str, Any]]:
    secret_overrides: dict[str, SecretStr | str] = {}
    non_secret_overrides: dict[str, Any] = {}
    if not overrides:
        return secret_overrides, non_secret_overrides
    for key, value in overrides.items():
        if key in _SECRET_SETTINGS_FIELD_TO_LOGICAL:
            secret_overrides[_SECRET_SETTINGS_FIELD_TO_LOGICAL[key]] = value
        elif key.startswith(("infrastructure.", "providers.")) and (
            key.endswith((".password", ".access_key", ".secret_key", ".token", ".auth", ".embedding_auth"))
        ):
            secret_overrides[key] = value
        else:
            non_secret_overrides[key] = value
    return secret_overrides, non_secret_overrides


def _apply_non_secret_overrides(
    domain_dicts: dict[str, dict[str, Any]],
    overrides: Mapping[str, Any],
    *,
    field_sources: dict[str, str],
) -> dict[str, Any]:
    """Apply explicit test/CLI overrides onto domain dicts; return unmapped Settings-only overrides."""
    extra_settings_overrides: dict[str, Any] = {}
    for key, value in overrides.items():
        if key in _SPEC_BY_SETTINGS_FIELD:
            spec = _SPEC_BY_SETTINGS_FIELD[key]
            if spec.domain in domain_dicts:
                val = str(value) if spec.settings_field == "DATA_DIR" and isinstance(value, Path) else value
                _set_nested(domain_dicts[spec.domain], spec.yaml_path, val)
                field_sources[spec.dotted_path] = "override"
            continue
        if "." in key:
            parts = key.split(".")
            domain = parts[0]
            if domain in domain_dicts and len(parts) >= 2:
                val = str(value) if key == "infrastructure.storage.data_dir" and isinstance(value, Path) else value
                _set_nested(domain_dicts[domain], tuple(parts[1:]), val)
                field_sources[key] = "override"
                continue
        extra_settings_overrides[key] = value
    return extra_settings_overrides


def _build_legacy_settings_kwargs(
    model_cls: type[Any],
    *,
    environ: Mapping[str, str] | None,
    env_file: str | Path | None,
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build kwargs for Legacy BaseSettings, honoring explicit custom environ dicts in tests."""
    field_names = set(model_cls.model_fields.keys())
    kwargs: dict[str, Any] = {}
    if environ is not None:
        # When an explicit environ mapping is provided (e.g. unit tests), isolate from
        # process os.environ by constructing from explicit dotenv (if any) + environ + overrides.
        dotenv_map: dict[str, str] = {}
        if env_file is not None:
            resolved_env = _resolve_path_from_project_root(env_file)
            if resolved_env.is_file():
                dotenv_map = {
                    k: v for k, v in dotenv_values(resolved_env, encoding="utf-8").items()
                    if isinstance(k, str) and v is not None
                }
        merged_env = {**dotenv_map, **dict(environ)}
        lower_lookup = {k.lower(): v for k, v in merged_env.items()}
        for fname, field_info in model_cls.model_fields.items():
            if fname in merged_env:
                kwargs[fname] = merged_env[fname]
            elif fname.lower() in lower_lookup:
                kwargs[fname] = lower_lookup[fname]
            elif not field_info.is_required():
                kwargs[fname] = field_info.get_default(call_default_factory=True)
        kwargs["_env_file"] = None
    elif env_file is not None:
        kwargs["_env_file"] = env_file

    if overrides:
        for k, v in overrides.items():
            if k in field_names:
                kwargs[k] = v
    return kwargs


def load_database_config(
    *,
    mode: str | None = None,
    config_dir: str | Path | None = None,
    profile: str | None = None,
    env_file: str | Path | None = None,
    secrets_dir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> LoadedDatabaseBundle:
    """Load ONLY the database configuration subdomain (used by Alembic & get_database_settings)."""
    from app.db.settings import DatabaseSettings

    env = os.environ if environ is None else environ
    resolved_mode, resolved_dir, effective_profile, warnings = resolve_config_mode(
        mode=mode,
        config_dir=config_dir,
        profile=profile,
        environ=env,
    )

    if resolved_mode == "legacy":
        kwargs = _build_legacy_settings_kwargs(
            DatabaseSettings,
            environ=environ,
            env_file=env_file,
            overrides=overrides,
        )
        try:
            db_settings = DatabaseSettings(**kwargs)
        except ValidationError as exc:
            raise ConfigValidationError(_format_pydantic_error(exc, "legacy database settings")) from exc
        pw_configured = bool(db_settings.DATABASE_PASSWORD.get_secret_value())
        secret_statuses = {
            "infrastructure.database.password": SecretStatus(
                logical_name="infrastructure.database.password",
                configured=pw_configured,
                source_kind="env" if pw_configured else "unset",
                source_name="DATABASE_PASSWORD",
            )
        }
        return LoadedDatabaseBundle(
            mode="legacy",
            schema_version="v3-legacy",
            profile="legacy",
            config_dir=None,
            sources=("schema_defaults", "dotenv:.env", "process_env"),
            field_sources={},
            secret_statuses=secret_statuses,
            compatibility_warnings=tuple(warnings),
            database_settings=db_settings,
            subdomain_config=None,
        )

    assert resolved_dir is not None
    dotenv_map, dotenv_source = _load_optional_dotenv(env_file, env)
    resolved_secrets_dir = _resolve_secrets_dir(secrets_dir, env)
    sources: list[str] = ["schema_defaults"]
    field_sources: dict[str, str] = {}

    infra_raw = load_yaml_mapping(resolved_dir / "infrastructure.yaml", label="infrastructure.yaml")
    sources.append("yaml:infrastructure.yaml")

    db_domain_raw: dict[str, Any] = {
        "schema_version": infra_raw.get("schema_version", CONFIG_SCHEMA_VERSION),
        "database": copy.deepcopy(infra_raw.get("database", {})),
    }
    if not isinstance(db_domain_raw["database"], dict):
        raise ConfigLoadError("infrastructure.yaml: 'database' must be a YAML mapping")
    _record_leaf_sources(db_domain_raw["database"], "infrastructure.database", "yaml:infrastructure.yaml", field_sources)

    overlay_raw, overlay_source = _load_profile_overlay(resolved_dir, effective_profile)
    if overlay_raw is not None and overlay_source is not None:
        sources.append(overlay_source)
        overlay_infra = overlay_raw.get("infrastructure")
        if overlay_infra is not None:
            if not isinstance(overlay_infra, dict):
                raise ConfigLoadError(f"{overlay_source}: 'infrastructure' must be a YAML mapping")
            overlay_db = overlay_infra.get("database")
            if overlay_db is not None:
                if not isinstance(overlay_db, dict):
                    raise ConfigLoadError(f"{overlay_source}: 'infrastructure.database' must be a YAML mapping")
                db_domain_raw["database"] = deep_merge(
                    db_domain_raw["database"],
                    overlay_db,
                    prefix="infrastructure.database",
                    source_label=overlay_source,
                    field_sources=field_sources,
                )

    if dotenv_source:
        sources.append(dotenv_source)
    sources.append("process_env")
    if resolved_secrets_dir is not None:
        sources.append("secrets_dir")

    domain_dicts = {"infrastructure": db_domain_raw}
    _apply_env_specs(
        domain_dicts,
        _DATABASE_ENV_SPECS,
        environ=env,
        dotenv_map=dotenv_map,
        field_sources=field_sources,
        warnings=warnings,
    )

    secret_overrides, non_secret_overrides = _extract_secret_overrides(overrides)
    if non_secret_overrides:
        sources.append("overrides")
        _apply_non_secret_overrides(domain_dicts, non_secret_overrides, field_sources=field_sources)

    try:
        subdomain = DatabaseSubdomainConfig.model_validate(domain_dicts["infrastructure"])
    except ValidationError as exc:
        raise ConfigValidationError(_format_pydantic_error(exc, "database subdomain")) from exc

    db_password, pw_status = _resolve_logical_secret(
        logical_name="infrastructure.database.password",
        primary_ref=subdomain.database.password_secret_ref,
        environ=env,
        dotenv_map=dotenv_map,
        secrets_dir=resolved_secrets_dir,
        override_value=secret_overrides.get("infrastructure.database.password"),
        warnings=warnings,
    )

    try:
        db_settings = DatabaseSettings(
            _env_file=None,
            DATABASE_HOST=subdomain.database.host,
            DATABASE_PORT=subdomain.database.port,
            DATABASE_NAME=subdomain.database.name,
            DATABASE_USER=subdomain.database.user,
            DATABASE_PASSWORD=db_password,
            DATABASE_SSL_MODE=subdomain.database.ssl_mode,
            DATABASE_POOL_SIZE=subdomain.database.pool.size,
            DATABASE_MAX_OVERFLOW=subdomain.database.pool.max_overflow,
            DATABASE_POOL_TIMEOUT_SECONDS=subdomain.database.pool.timeout_seconds,
            DATABASE_CONNECT_TIMEOUT_SECONDS=subdomain.database.pool.connect_timeout_seconds,
        )
    except ValidationError as exc:
        raise ConfigValidationError(_format_pydantic_error(exc, "database settings projection")) from exc

    return LoadedDatabaseBundle(
        mode="yaml",
        schema_version=subdomain.schema_version,
        profile=effective_profile,
        config_dir=resolved_dir,
        sources=tuple(sources),
        field_sources=field_sources,
        secret_statuses={"infrastructure.database.password": pw_status},
        compatibility_warnings=tuple(warnings),
        database_settings=db_settings,
        subdomain_config=subdomain,
    )


def _compute_provider_statuses(
    v4_config: V4Config,
    secret_statuses: Mapping[str, SecretStatus],
) -> dict[str, ProviderStatus]:
    statuses: dict[str, ProviderStatus] = {}
    for pid, entry in v4_config.providers.providers.items():
        auth_status = secret_statuses.get(f"providers.{pid}.auth")
        creds_configured = bool(auth_status and auth_status.configured)
        if not entry.enabled:
            available = False
            reason: str | None = "provider_disabled"
        elif entry.auth.optional or creds_configured:
            available = True
            reason = None
        else:
            available = False
            reason = "missing_credentials"
        statuses[pid] = ProviderStatus(
            provider_id=pid,
            display_name=entry.display_name,
            kind=entry.kind,
            adapter=entry.adapter,
            enabled=entry.enabled,
            available=available,
            availability_reason=reason,
            auth_optional=entry.auth.optional,
            credentials_configured=creds_configured,
            supported_capabilities=tuple(entry.supported_capabilities),
        )
    return statuses


def _compute_legacy_provider_statuses(settings: Any) -> dict[str, ProviderStatus]:
    cloud_configured = bool(settings.VLM_API_KEY.get_secret_value().strip())
    local_configured = bool(settings.CDP_LOCAL_MODEL_API_KEY.get_secret_value().strip())
    return {
        "local": ProviderStatus(
            provider_id="local",
            display_name="Local LlamaSwap",
            kind="local",
            adapter="llama_swap",
            enabled=True,
            available=bool(settings.LLAMA_SWAP_BASE_URL.strip()),
            availability_reason=None if settings.LLAMA_SWAP_BASE_URL.strip() else "missing_endpoint",
            auth_optional=True,
            credentials_configured=local_configured,
            supported_capabilities=("vlm_caption", "embedding", "reranker"),
        ),
        "cloud": ProviderStatus(
            provider_id="cloud",
            display_name="SiliconFlow",
            kind="cloud",
            adapter="siliconflow",
            enabled=True,
            available=bool(settings.VLM_API_BASE_URL.strip()) and cloud_configured,
            availability_reason=None if (settings.VLM_API_BASE_URL.strip() and cloud_configured) else "missing_credentials",
            auth_optional=False,
            credentials_configured=cloud_configured,
            supported_capabilities=("vlm_caption", "embedding", "reranker"),
        ),
    }


def load_config(
    *,
    mode: str | None = None,
    config_dir: str | Path | None = None,
    profile: str | None = None,
    env_file: str | Path | None = None,
    secrets_dir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    yaml_patches: Mapping[str, dict[str, Any]] | None = None,
) -> LoadedConfigBundle:
    """Load the full application configuration in either Legacy Mode or YAML Mode."""
    from app.core.config import Settings
    from app.db.settings import DatabaseSettings

    env = os.environ if environ is None else environ
    resolved_mode, resolved_dir, effective_profile, warnings = resolve_config_mode(
        mode=mode,
        config_dir=config_dir,
        profile=profile,
        environ=env,
    )

    if resolved_mode == "legacy":
        if yaml_patches is not None:
            raise ConfigValidationError("A YAML profile is required for configuration drafts")
        settings_kwargs = _build_legacy_settings_kwargs(
            Settings,
            environ=environ,
            env_file=env_file,
            overrides=overrides,
        )
        db_kwargs = _build_legacy_settings_kwargs(
            DatabaseSettings,
            environ=environ,
            env_file=env_file,
            overrides=overrides,
        )

        try:
            app_settings = Settings(**settings_kwargs)
            db_settings = DatabaseSettings(**db_kwargs)
        except ValidationError as exc:
            raise ConfigValidationError(_format_pydantic_error(exc, "legacy settings")) from exc

        if "CDP_EXECUTION_MODE" in env:
            if "CDP_P3_EXECUTION_MODE" in env:
                warnings.append(
                    "Both legacy env 'CDP_P3_EXECUTION_MODE' and new env 'CDP_EXECUTION_MODE' are set; "
                    "using 'CDP_EXECUTION_MODE'."
                )
            exec_mode_raw = env["CDP_EXECUTION_MODE"]
        else:
            exec_mode_raw = env.get("CDP_P3_EXECUTION_MODE", "legacy")
        exec_mode = exec_mode_raw.strip().lower()
        if exec_mode not in {"legacy", "durable"}:
            raise ConfigValidationError("CDP_P3_EXECUTION_MODE must be legacy or durable")

        raw_trusted = (
            env["CDP_TRUSTED_HTTP_HOSTS"]
            if "CDP_TRUSTED_HTTP_HOSTS" in env
            else env.get("CDP_P5_TRUSTED_HTTP_HOSTS", "")
        )
        trusted_hosts = tuple(
            host.strip().lower()
            for host in raw_trusted.split(",")
            if host.strip()
        )
        secret_statuses = {
            "infrastructure.database.password": SecretStatus(
                "infrastructure.database.password",
                bool(db_settings.DATABASE_PASSWORD.get_secret_value()),
                "env" if db_settings.DATABASE_PASSWORD.get_secret_value() else "unset",
                "DATABASE_PASSWORD",
            ),
            "infrastructure.minio.access_key": SecretStatus(
                "infrastructure.minio.access_key",
                bool(app_settings.MINIO_ACCESS_KEY.get_secret_value()),
                "env" if app_settings.MINIO_ACCESS_KEY.get_secret_value() else "unset",
                "MINIO_ACCESS_KEY",
            ),
            "infrastructure.minio.secret_key": SecretStatus(
                "infrastructure.minio.secret_key",
                bool(app_settings.MINIO_SECRET_KEY.get_secret_value()),
                "env" if app_settings.MINIO_SECRET_KEY.get_secret_value() else "unset",
                "MINIO_SECRET_KEY",
            ),
            "infrastructure.milvus.token": SecretStatus(
                "infrastructure.milvus.token",
                bool(app_settings.CDP_MILVUS_TOKEN.get_secret_value()),
                "env" if app_settings.CDP_MILVUS_TOKEN.get_secret_value() else "unset",
                "CDP_MILVUS_TOKEN",
            ),
            "providers.cloud.auth": SecretStatus(
                "providers.cloud.auth",
                bool(app_settings.VLM_API_KEY.get_secret_value()),
                "env" if app_settings.VLM_API_KEY.get_secret_value() else "unset",
                "VLM_API_KEY",
            ),
            "providers.cloud.retrieval_override.auth": SecretStatus(
                "providers.cloud.retrieval_override.auth",
                bool(app_settings.CDP_CLOUD_RETRIEVAL_API_KEY.get_secret_value()),
                "env" if app_settings.CDP_CLOUD_RETRIEVAL_API_KEY.get_secret_value() else "unset",
                "CDP_CLOUD_RETRIEVAL_API_KEY",
            ),
            "providers.local.auth": SecretStatus(
                "providers.local.auth",
                bool(app_settings.CDP_LOCAL_MODEL_API_KEY.get_secret_value()),
                "env" if app_settings.CDP_LOCAL_MODEL_API_KEY.get_secret_value() else "unset",
                "CDP_LOCAL_MODEL_API_KEY",
            ),
            "providers.local.embedding_auth": SecretStatus(
                "providers.local.embedding_auth",
                bool(app_settings.CDP_EMBEDDING_API_KEY.get_secret_value()),
                "env" if app_settings.CDP_EMBEDDING_API_KEY.get_secret_value() else "unset",
                "CDP_EMBEDDING_API_KEY",
            ),
        }
        return LoadedConfigBundle(
            mode="legacy",
            schema_version="v3-legacy",
            profile="legacy",
            config_dir=None,
            sources=("schema_defaults", "dotenv:.env", "process_env"),
            field_sources={},
            secret_statuses=secret_statuses,
            provider_statuses=_compute_legacy_provider_statuses(app_settings),
            compatibility_warnings=tuple(warnings),
            execution_mode=exec_mode,
            trusted_http_hosts=trusted_hosts,
            settings=app_settings,
            database_settings=db_settings,
            v4_config=None,
        )

    # ---------- YAML Mode ----------
    assert resolved_dir is not None
    dotenv_map, dotenv_source = _load_optional_dotenv(env_file, env)
    resolved_secrets_dir = _resolve_secrets_dir(secrets_dir, env)
    sources: list[str] = ["schema_defaults"]
    field_sources: dict[str, str] = {}

    domain_dicts: dict[str, dict[str, Any]] = {}
    for domain_name, filename in REQUIRED_YAML_DOMAINS:
        raw_domain = load_yaml_mapping(resolved_dir / filename, label=filename)
        domain_dicts[domain_name] = raw_domain
        sources.append(f"yaml:{filename}")
        _record_leaf_sources(raw_domain, domain_name, f"yaml:{filename}", field_sources)

    overlay_raw, overlay_source = _load_profile_overlay(resolved_dir, effective_profile)
    if overlay_raw is not None and overlay_source is not None:
        sources.append(overlay_source)
        for domain_name, _ in REQUIRED_YAML_DOMAINS:
            overlay_section = overlay_raw.get(domain_name)
            if overlay_section is not None:
                if not isinstance(overlay_section, dict):
                    raise ConfigLoadError(f"{overlay_source}: '{domain_name}' must be a YAML mapping")
                if domain_name == "providers" and "providers" not in overlay_section:
                    # Allow ergonomic overlay syntax:
                    #   providers:
                    #     local: { base_url: ... }
                    base_providers = domain_dicts["providers"].get("providers")
                    if not isinstance(base_providers, dict):
                        raise ConfigLoadError("providers.yaml: 'providers' must be a YAML mapping")
                    domain_dicts["providers"]["providers"] = deep_merge(
                        base_providers,
                        overlay_section,
                        prefix="providers.providers",
                        source_label=overlay_source,
                        field_sources=field_sources,
                    )
                else:
                    domain_dicts[domain_name] = deep_merge(
                        domain_dicts[domain_name],
                        overlay_section,
                        prefix=domain_name,
                        source_label=overlay_source,
                        field_sources=field_sources,
                    )

    if yaml_patches:
        for domain_name, changes in yaml_patches.items():
            if domain_name not in domain_dicts:
                raise ConfigValidationError("Unknown configuration domain")
            _scan_forbidden_raw_secrets(changes, source_label="draft")
            domain_dicts[domain_name] = deep_merge(domain_dicts[domain_name], changes, prefix=domain_name,
                                                  source_label="draft", field_sources=field_sources)
        try:
            V4Config.model_validate(domain_dicts)
        except ValidationError as exc:
            raise ConfigValidationError(_format_pydantic_error(exc, "Draft YAML")) from None
    yaml_domains = copy.deepcopy(domain_dicts)
    yaml_field_sources = dict(field_sources)

    if dotenv_source:
        sources.append(dotenv_source)
    sources.append("process_env")
    if resolved_secrets_dir is not None:
        sources.append("secrets_dir")

    _apply_env_specs(
        domain_dicts,
        _FULL_ENV_SPECS,
        environ=env,
        dotenv_map=dotenv_map,
        field_sources=field_sources,
        warnings=warnings,
    )

    secret_overrides, non_secret_overrides = _extract_secret_overrides(overrides)
    extra_settings_overrides: dict[str, Any] = {}
    if non_secret_overrides:
        sources.append("overrides")
        extra_settings_overrides = _apply_non_secret_overrides(
            domain_dicts,
            non_secret_overrides,
            field_sources=field_sources,
        )

    root_schema_version = (
        (overlay_raw.get("schema_version") if overlay_raw else None)
        or domain_dicts["infrastructure"].get("schema_version")
        or CONFIG_SCHEMA_VERSION
    )
    try:
        v4_config = V4Config.model_validate({
            "schema_version": root_schema_version,
            "infrastructure": domain_dicts["infrastructure"],
            "providers": domain_dicts["providers"],
            "processing": domain_dicts["processing"],
            "retrieval": domain_dicts["retrieval"],
        })
    except ValidationError as exc:
        raise ConfigValidationError(_format_pydantic_error(exc, "yaml config")) from exc

    # Resolve all secrets strictly
    resolved_secrets: dict[str, SecretStr] = {}
    secret_statuses: dict[str, SecretStatus] = {}

    def _resolve(logical_name: str, primary_ref: str, legacy_ref: str = "") -> SecretStr:
        sec, status = _resolve_logical_secret(
            logical_name=logical_name,
            primary_ref=primary_ref,
            legacy_ref=legacy_ref,
            environ=env,
            dotenv_map=dotenv_map,
            secrets_dir=resolved_secrets_dir,
            override_value=secret_overrides.get(logical_name),
            warnings=warnings,
        )
        resolved_secrets[logical_name] = sec
        secret_statuses[logical_name] = status
        return sec

    infra = v4_config.infrastructure
    proc = v4_config.processing

    db_password = _resolve("infrastructure.database.password", infra.database.password_secret_ref)
    minio_access = _resolve("infrastructure.minio.access_key", infra.minio.access_key_secret_ref)
    minio_secret = _resolve("infrastructure.minio.secret_key", infra.minio.secret_key_secret_ref)
    milvus_token = _resolve("infrastructure.milvus.token", infra.milvus.token_secret_ref)

    for pid, entry in v4_config.providers.providers.items():
        _resolve(f"providers.{pid}.auth", entry.auth.secret_ref, entry.auth.legacy_secret_ref)
        if entry.auth.embedding_secret_ref:
            _resolve(f"providers.{pid}.embedding_auth", entry.auth.embedding_secret_ref)
        if entry.retrieval_override and entry.retrieval_override.auth_secret_ref:
            _resolve(f"providers.{pid}.retrieval_override.auth", entry.retrieval_override.auth_secret_ref)

    local_provider = v4_config.providers.providers["local"]
    cloud_provider = v4_config.providers.providers["cloud"]
    cloud_override = cloud_provider.retrieval_override

    resolved_data_dir = _resolve_path_from_project_root(infra.storage.data_dir)

    ret = v4_config.retrieval
    settings_payload: dict[str, Any] = {
        "APP_NAME": infra.api.app_name,
        "APP_HOST": infra.api.host,
        "APP_PORT": infra.api.port,
        "ASSET_BASE_URL": infra.api.asset_base_url,
        "DATA_DIR": resolved_data_dir,
        "MAX_FILES_PER_BATCH": proc.upload.max_files_per_batch,
        "MAX_FILE_SIZE_MB": proc.upload.max_file_size_mb,
        "UPLOAD_READ_CHUNK_BYTES": proc.upload.read_chunk_bytes,
        "PIPELINE_STAGE_TIMEOUT_SECONDS": proc.pipeline.stage_timeout_seconds,
        "CDP_RETRIEVAL_DEFAULT_PROVIDER": ret.default_provider_id,
        "MINERU_API_BASE_URL": infra.mineru.api_base_url,
        "MINERU_BACKEND": proc.mineru.backend,
        "MINERU_VLM_SERVER_URL": infra.mineru.vlm_server_url,
        "MINERU_POLL_INTERVAL_SECONDS": proc.mineru.poll_interval_seconds,
        "MINERU_TASK_TIMEOUT_SECONDS": proc.mineru.task_timeout_seconds,
        "MINERU_MAX_CONCURRENT": proc.mineru.max_concurrent,
        "MINERU_HTTP_CONNECT_TIMEOUT_SECONDS": infra.mineru.http_timeout.connect_seconds,
        "MINERU_HTTP_READ_TIMEOUT_SECONDS": infra.mineru.http_timeout.read_seconds,
        "MINERU_HTTP_WRITE_TIMEOUT_SECONDS": infra.mineru.http_timeout.write_seconds,
        "MINERU_HTTP_POOL_TIMEOUT_SECONDS": infra.mineru.http_timeout.pool_seconds,
        "VLM_API_BASE_URL": cloud_provider.base_url,
        "VLM_API_KEY": resolved_secrets["providers.cloud.auth"],
        "LLAMA_SWAP_BASE_URL": local_provider.base_url,
        "VLM_MODEL": cloud_provider.legacy_defaults.vlm_model or "qwen3.5-4b",
        "VLM_TIMEOUT_SECONDS": proc.caption.timeout_seconds,
        "VLM_MAX_CONCURRENCY": proc.caption.max_concurrency,
        "VLM_TABLE_MAX_CONCURRENCY": proc.caption.table_max_concurrency,
        "VLM_RUNTIME_MAX_CONCURRENCY_CAP": proc.caption.runtime_max_concurrency_cap,
        "VLM_MAX_RETRIES": proc.caption.max_retries,
        "WORKER_LEASE_SECONDS": proc.worker.lease_seconds,
        "WORKER_HEARTBEAT_INTERVAL_SECONDS": proc.worker.heartbeat_interval_seconds,
        "WORKER_POLL_SECONDS": proc.worker.poll_seconds,
        "WORKER_MAX_ATTEMPTS": proc.worker.max_attempts,
        "WORKER_RETRY_DELAY_SECONDS": proc.worker.retry_delay_seconds,
        "WORKER_RECOVERY_BATCH_LIMIT": proc.worker.recovery_batch_limit,
        "WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS": proc.worker.auto_index_retry_delay_seconds,
        "WORKER_SHUTDOWN_GRACE_SECONDS": proc.worker.shutdown_grace_seconds,
        "WORKER_CONCURRENCY": proc.worker.concurrency,
        "CHUNKER_VERSION": proc.chunking.version,
        "CHUNK_MAX_CHARS": proc.chunking.max_chars,
        "CHUNK_MIN_CHARS": proc.chunking.min_chars,
        "CDP_EMBEDDING_BATCH_SIZE": ret.embedding.batch_size,
        "CDP_EMBEDDING_TIMEOUT_SECONDS": ret.embedding.timeout_seconds,
        "CDP_EMBEDDING_MAX_RETRIES": ret.embedding.max_retries,
        "CDP_SEARCH_DEFAULT_MODE": ret.search.default_mode,
        "CDP_SEARCH_CANDIDATE_TOP_K": ret.search.candidate_top_k,
        "CDP_SEARCH_KEYWORD_TOP_K": ret.search.keyword_top_k,
        "CDP_SEARCH_FINAL_TOP_K": ret.search.final_top_k,
        "CDP_SEARCH_MAX_CANDIDATE_TOP_K": ret.search.max_candidate_top_k,
        "CDP_SEARCH_MAX_KEYWORD_TOP_K": ret.search.max_keyword_top_k,
        "CDP_SEARCH_MAX_FINAL_TOP_K": ret.search.max_final_top_k,
        "CDP_SEARCH_MAX_QUERY_CHARS": ret.search.max_query_chars,
        "CDP_SEARCH_MAX_READY_INDEXES": ret.search.max_ready_indexes,
        "CDP_RRF_K": ret.rrf.k,
        "CDP_RRF_MAX_CANDIDATES": ret.rrf.max_candidates,
        "CDP_RERANK_MAX_CANDIDATES": ret.reranker.max_candidates,
        "CDP_RERANK_TIMEOUT_SECONDS": ret.reranker.timeout_seconds,
        "CDP_LOG_LEVEL": infra.logging.level,
        "CDP_LOG_FORMAT": infra.logging.format,
        "EMBEDDING_MODEL": local_provider.legacy_defaults.embedding_model or "qwen3-embedding-0.6b",
        "RERANK_MODEL": local_provider.legacy_defaults.rerank_model or "qwen3-reranker-0.6b",
        "CDP_LOCAL_MODEL_API_KEY": resolved_secrets["providers.local.auth"],
        "CDP_EMBEDDING_API_KEY": resolved_secrets.get("providers.local.embedding_auth", SecretStr("")),
        "CDP_MILVUS_URI": infra.milvus.uri,
        "CDP_MILVUS_TOKEN": milvus_token,
        "CDP_MILVUS_TIMEOUT_SECONDS": infra.milvus.timeout_seconds,
        "CDP_LOCAL_VLM_MODEL": local_provider.legacy_defaults.vlm_model or "qwen3.5-4b",
        "CDP_CLOUD_RETRIEVAL_URL": cloud_override.base_url if cloud_override else "",
        "CDP_CLOUD_RETRIEVAL_API_KEY": resolved_secrets.get("providers.cloud.retrieval_override.auth", SecretStr("")),
        "CDP_CLOUD_EMBEDDING_MODEL": cloud_override.embedding_model if cloud_override else "BAAI/bge-m3",
        "CDP_CLOUD_EMBEDDING_DIM": cloud_override.embedding_dim if cloud_override else 1024,
        "CDP_CLOUD_RERANK_MODEL": cloud_override.rerank_model if cloud_override else "BAAI/bge-reranker-v2-m3",
        "VLM_PROVIDER_ID": "",
        "VLM_CONFIG_FINGERPRINT": "",
        "VLM_PROMPT_VERSION": "",
        "VLM_CAPTION_LANGUAGE": proc.caption.default_language,
        "VLM_RECAPTION_SOURCE": "",
        "MINIO_ENDPOINT": infra.minio.endpoint,
        "MINIO_SECURE": infra.minio.secure,
        "MINIO_ACCESS_KEY": minio_access,
        "MINIO_SECRET_KEY": minio_secret,
        "MINIO_BUCKET": infra.minio.bucket,
        "MINIO_ORIGINALS_BUCKET": infra.minio.originals_bucket,
        "MINIO_ARTIFACTS_BUCKET": infra.minio.artifacts_bucket,
        "MINIO_PUBLIC_BASE_URL": infra.minio.public_base_url,
    }
    for extra_key, extra_val in extra_settings_overrides.items():
        if extra_key in Settings.model_fields:
            settings_payload[extra_key] = extra_val
        else:
            raise ConfigValidationError(f"Unknown configuration override field: '{extra_key}'")

    try:
        app_settings = Settings(_env_file=None, **settings_payload)
        app_settings._provider_entries = v4_config.providers.providers
        app_settings._provider_secrets = {
            name: value for name, value in resolved_secrets.items() if name.startswith("providers.")
        }
        db_settings = DatabaseSettings(
            _env_file=None,
            DATABASE_HOST=infra.database.host,
            DATABASE_PORT=infra.database.port,
            DATABASE_NAME=infra.database.name,
            DATABASE_USER=infra.database.user,
            DATABASE_PASSWORD=db_password,
            DATABASE_SSL_MODE=infra.database.ssl_mode,
            DATABASE_POOL_SIZE=infra.database.pool.size,
            DATABASE_MAX_OVERFLOW=infra.database.pool.max_overflow,
            DATABASE_POOL_TIMEOUT_SECONDS=infra.database.pool.timeout_seconds,
            DATABASE_CONNECT_TIMEOUT_SECONDS=infra.database.pool.connect_timeout_seconds,
        )
    except ValidationError as exc:
        raise ConfigValidationError(_format_pydantic_error(exc, "settings projection")) from exc

    provider_statuses = _compute_provider_statuses(v4_config, secret_statuses)
    return LoadedConfigBundle(
        mode="yaml",
        schema_version=v4_config.schema_version,
        profile=effective_profile,
        config_dir=resolved_dir,
        sources=tuple(sources),
        field_sources=field_sources,
        secret_statuses=secret_statuses,
        provider_statuses=provider_statuses,
        compatibility_warnings=tuple(warnings),
        execution_mode=proc.execution_mode,
        trusted_http_hosts=tuple(infra.milvus.trusted_http_hosts),
        settings=app_settings,
        database_settings=db_settings,
        v4_config=v4_config,
        yaml_domains=yaml_domains,
        yaml_field_sources=yaml_field_sources,
    )


def validate_role_requirements(
    bundle: LoadedConfigBundle | LoadedDatabaseBundle,
    role: ConfigRole,
) -> None:
    """Validate role-specific required infrastructure credentials without triggering probes."""
    if role == "alembic":
        if not bundle.database_settings.DATABASE_PASSWORD.get_secret_value():
            raise ConfigValidationError(
                "Missing required secret for role 'alembic': infrastructure.database.password (DATABASE_PASSWORD)"
            )
        return

    if not isinstance(bundle, LoadedConfigBundle):
        raise ConfigValidationError(f"Full configuration bundle is required for role '{role}'")

    if role == "worker":
        if not bundle.database_settings.DATABASE_PASSWORD.get_secret_value():
            raise ConfigValidationError(
                "Missing required secret for role 'worker': infrastructure.database.password (DATABASE_PASSWORD)"
            )
        if not bundle.settings.MINERU_API_BASE_URL.strip():
            raise ConfigValidationError(
                "Missing required setting for role 'worker': infrastructure.mineru.api_base_url"
            )
        return

    if role == "api":
        if bundle.execution_mode == "durable" and not bundle.database_settings.DATABASE_PASSWORD.get_secret_value():
            raise ConfigValidationError(
                "Missing required secret for durable 'api' role: infrastructure.database.password (DATABASE_PASSWORD)"
            )
