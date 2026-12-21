"""Strongly-typed V4 S1 configuration schemas and validators.

YAML files store only non-secret configuration and uppercase secret reference
names (never raw credentials). Dynamic model catalogs remain out of YAML and
are deferred to PostgreSQL in S3.
"""
from __future__ import annotations

import math
import re
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CONFIG_SCHEMA_VERSION = "v4.s1"

_SECRET_REF_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,127}$")
_PROVIDER_ID_RE = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_PROFILE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")


def validate_profile_name(value: str) -> str:
    cleaned = value.strip().lower()
    if not cleaned:
        return ""
    if not _PROFILE_NAME_RE.fullmatch(cleaned):
        raise ValueError("Deployment profile name must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    return cleaned


def validate_secret_ref(value: str, *, allow_empty: bool = False) -> str:
    cleaned = value.strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("Secret reference must not be blank")
    if not _SECRET_REF_RE.fullmatch(cleaned):
        # Never echo the rejected value in case a raw credential was pasted into YAML.
        raise ValueError(
            "Secret reference must be an uppercase environment variable name matching ^[A-Z][A-Z0-9_]{1,127}$"
        )
    return cleaned


def validate_endpoint_url(
    value: str,
    *,
    allow_empty: bool = False,
    require_https: bool = False,
    allow_grpc: bool = False,
) -> str:
    cleaned = value.strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("URL must not be blank")
    parsed = urlsplit(cleaned)
    allowed_schemes = {"http", "https"} | ({"grpc", "grpcs"} if allow_grpc else set())
    if parsed.scheme not in allowed_schemes:
        raise ValueError(f"URL scheme must be one of {sorted(allowed_schemes)}")
    if require_https and parsed.scheme != "https":
        raise ValueError("Cloud provider endpoints require HTTPS")
    if not parsed.hostname:
        raise ValueError("URL must contain a valid hostname")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL must not embed credentials (userinfo is forbidden)")
    if parsed.query or parsed.fragment:
        raise ValueError("URL must not contain query parameters or fragments")
    # Accessing parsed.port validates 1..65535 when a port is present.
    port = parsed.port
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("URL port must be between 1 and 65535")
    return cleaned.rstrip("/")


def validate_host_port(value: str, *, allow_empty: bool = False) -> str:
    cleaned = value.strip()
    if not cleaned:
        if allow_empty:
            return ""
        raise ValueError("Endpoint host[:port] must not be blank")
    if "://" in cleaned or "/" in cleaned or "?" in cleaned or "#" in cleaned or "@" in cleaned:
        raise ValueError("Endpoint must be host or host:port without scheme, path, or credentials")
    parsed = urlsplit(f"http://{cleaned}")
    if not parsed.hostname:
        raise ValueError("Endpoint must contain a valid hostname")
    port = parsed.port
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("Endpoint port must be between 1 and 65535")
    return cleaned


def sanitize_url(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        return ""
    try:
        parsed = urlsplit(cleaned)
        if not parsed.scheme or not parsed.hostname:
            return "<invalid-url>"
        port = f":{parsed.port}" if parsed.port else ""
        path = parsed.path.rstrip("/")
        return f"{parsed.scheme}://{parsed.hostname}{port}{path}"
    except ValueError:
        return "<invalid-url>"


def _ensure_nonblank(value: str, label: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{label} must not be blank")
    return cleaned


def _ensure_finite_positive(value: float, label: str) -> float:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return float(value)


class StrictSchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- Infrastructure ----------


class ApiConfig(StrictSchemaModel):
    app_name: str = "Complex Document Processor"
    host: str = "127.0.0.1"
    port: int = Field(default=18181, ge=1, le=65535)
    asset_base_url: str = "http://127.0.0.1:18181"

    @field_validator("app_name", "host")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        return _ensure_nonblank(value, "API host/name")

    @field_validator("asset_base_url")
    @classmethod
    def _asset_url(cls, value: str) -> str:
        return validate_endpoint_url(value)


class StorageConfig(StrictSchemaModel):
    data_dir: str = "data"

    @field_validator("data_dir")
    @classmethod
    def _valid_dir(cls, value: str) -> str:
        cleaned = _ensure_nonblank(value, "storage.data_dir")
        if "\x00" in cleaned:
            raise ValueError("storage.data_dir must not contain NUL bytes")
        return cleaned


class DatabasePoolConfig(StrictSchemaModel):
    size: int = Field(default=3, ge=1, le=20)
    max_overflow: int = Field(default=2, ge=0, le=20)
    timeout_seconds: int = Field(default=10, ge=1, le=120)
    connect_timeout_seconds: int = Field(default=5, ge=1, le=60)


class DatabaseConfig(StrictSchemaModel):
    host: str = "127.0.0.1"
    port: int = Field(default=5432, ge=1, le=65535)
    name: Literal["document_rag"] = "document_rag"
    user: str = "cdp_app"
    password_secret_ref: str = "DATABASE_PASSWORD"
    ssl_mode: Literal["", "disable", "allow", "prefer", "require", "verify-ca", "verify-full"] = ""
    pool: DatabasePoolConfig = Field(default_factory=DatabasePoolConfig)

    @field_validator("host", "user")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        return _ensure_nonblank(value, "database host/user")

    @field_validator("password_secret_ref")
    @classmethod
    def _secret_ref(cls, value: str) -> str:
        return validate_secret_ref(value)


class MinioConfig(StrictSchemaModel):
    endpoint: str = "127.0.0.1:9000"
    secure: bool = False
    access_key_secret_ref: str = "MINIO_ACCESS_KEY"
    secret_key_secret_ref: str = "MINIO_SECRET_KEY"
    bucket: str = "complex-document-assets"
    public_base_url: str = ""
    originals_bucket: str = "cdp-originals"
    artifacts_bucket: str = "cdp-artifacts"

    @field_validator("endpoint")
    @classmethod
    def _endpoint(cls, value: str) -> str:
        return validate_host_port(value, allow_empty=True)

    @field_validator("access_key_secret_ref", "secret_key_secret_ref")
    @classmethod
    def _secret_ref(cls, value: str) -> str:
        return validate_secret_ref(value)

    @field_validator("bucket", "originals_bucket", "artifacts_bucket")
    @classmethod
    def _bucket(cls, value: str) -> str:
        cleaned = _ensure_nonblank(value, "MinIO bucket")
        if not _BUCKET_RE.fullmatch(cleaned):
            raise ValueError("MinIO bucket name must be a valid S3 bucket identifier")
        return cleaned

    @field_validator("public_base_url")
    @classmethod
    def _public_url(cls, value: str) -> str:
        return validate_endpoint_url(value, allow_empty=True)


class MilvusConfig(StrictSchemaModel):
    uri: str = "http://127.0.0.1:19530"
    token_secret_ref: str = "CDP_MILVUS_TOKEN"
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    trusted_http_hosts: list[str] = Field(default_factory=list)

    @field_validator("timeout_seconds")
    @classmethod
    def _timeout(cls, value: float) -> float:
        return _ensure_finite_positive(value, "milvus.timeout_seconds")

    @field_validator("uri")
    @classmethod
    def _uri(cls, value: str) -> str:
        # Intranet HTTP hosts (e.g. http://milvus-standalone:19530) are allowed
        # by existing V3 deployment contracts.
        return validate_endpoint_url(value, allow_grpc=True)

    @field_validator("token_secret_ref")
    @classmethod
    def _secret_ref(cls, value: str) -> str:
        return validate_secret_ref(value, allow_empty=True)

    @field_validator("trusted_http_hosts")
    @classmethod
    def _trusted_hosts(cls, value: list[str]) -> list[str]:
        from ipaddress import ip_address

        normalized: list[str] = []
        seen: set[str] = set()
        if len(value) > 64:
            raise ValueError("milvus.trusted_http_hosts must contain at most 64 hosts")
        for item in value:
            host = item.strip().lower()
            if not host:
                raise ValueError("milvus.trusted_http_hosts entries must not be blank")
            if "*" in host:
                raise ValueError("milvus.trusted_http_hosts must not contain wildcards")
            if any(ch in host for ch in ("/", "@", "?", "#", " ", "\t", "\r", "\n")):
                raise ValueError("milvus.trusted_http_hosts must contain bare hostnames or IP addresses only")
            # Allow bare IPv6 literals (without brackets) or bare IPv4 / DNS hostnames (no port).
            is_ip = False
            try:
                ip_address(host)
                is_ip = True
            except ValueError:
                pass
            if not is_ip:
                if ":" in host or not re.fullmatch(
                    r"(?=.{1,253}$)[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]{0,61}[a-z0-9_])?)*",
                    host,
                ):
                    raise ValueError("milvus.trusted_http_hosts must contain valid bare hostnames or IP addresses")
            if host not in seen:
                seen.add(host)
                normalized.append(host)
        return normalized


class MinerUHttpTimeoutConfig(StrictSchemaModel):
    connect_seconds: float = 5.0
    read_seconds: float = 90.0
    write_seconds: float = 120.0
    pool_seconds: float = 5.0

    @field_validator("connect_seconds", "read_seconds", "write_seconds", "pool_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        return _ensure_finite_positive(value, "mineru.http_timeout")


class MinerUInfraConfig(StrictSchemaModel):
    api_base_url: str = "http://127.0.0.1:18080"
    vlm_server_url: str = "http://127.0.0.1:19292"
    http_timeout: MinerUHttpTimeoutConfig = Field(default_factory=MinerUHttpTimeoutConfig)

    @field_validator("api_base_url", "vlm_server_url")
    @classmethod
    def _url(cls, value: str) -> str:
        return validate_endpoint_url(value)


class LoggingConfig(StrictSchemaModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: Literal["text", "json"] = "text"


class InfrastructureConfig(StrictSchemaModel):
    schema_version: str = CONFIG_SCHEMA_VERSION
    api: ApiConfig = Field(default_factory=ApiConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    minio: MinioConfig = Field(default_factory=MinioConfig)
    milvus: MilvusConfig = Field(default_factory=MilvusConfig)
    mineru: MinerUInfraConfig = Field(default_factory=MinerUInfraConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("schema_version")
    @classmethod
    def _version(cls, value: str) -> str:
        return _ensure_nonblank(value, "schema_version")


class DatabaseSubdomainConfig(StrictSchemaModel):
    """Minimal DB-only configuration contract used by Alembic and DB-only entrypoints."""

    schema_version: str = CONFIG_SCHEMA_VERSION
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)

    @field_validator("schema_version")
    @classmethod
    def _version(cls, value: str) -> str:
        return _ensure_nonblank(value, "schema_version")


# ---------- Providers ----------


class ProviderAuthConfig(StrictSchemaModel):
    optional: bool = False
    secret_ref: str
    legacy_secret_ref: str = ""
    embedding_secret_ref: str = ""

    @field_validator("secret_ref")
    @classmethod
    def _secret_ref(cls, value: str) -> str:
        return validate_secret_ref(value)

    @field_validator("legacy_secret_ref", "embedding_secret_ref")
    @classmethod
    def _optional_secret_ref(cls, value: str) -> str:
        return validate_secret_ref(value, allow_empty=True)


class ProviderTimeoutConfig(StrictSchemaModel):
    chat_seconds: float = 120.0
    caption_seconds: float = 120.0
    embedding_seconds: float = 90.0
    reranker_seconds: float = 90.0

    @field_validator("caption_seconds", "embedding_seconds", "reranker_seconds", "chat_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        return _ensure_finite_positive(value, "provider timeout")


class ProviderRetryConfig(StrictSchemaModel):
    chat_max_retries: int = Field(default=0, ge=0, le=0)
    caption_max_retries: int = Field(default=2, ge=0, le=5)
    embedding_max_retries: int = Field(default=2, ge=0, le=4)
    reranker_max_retries: int = Field(default=1, ge=0, le=4)


class ProviderConcurrencyConfig(StrictSchemaModel):
    registry_slots_per_process: int = Field(default=1, ge=1, le=64)
    caption_per_document: int = Field(default=3, ge=1, le=16)


class CloudRetrievalOverrideConfig(StrictSchemaModel):
    base_url: str = ""
    auth_secret_ref: str = "CDP_CLOUD_RETRIEVAL_API_KEY"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = Field(default=1024, ge=1, le=65536)
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    @field_validator("base_url")
    @classmethod
    def _base_url(cls, value: str) -> str:
        return validate_endpoint_url(value, allow_empty=True)

    @field_validator("auth_secret_ref")
    @classmethod
    def _secret_ref(cls, value: str) -> str:
        return validate_secret_ref(value, allow_empty=True)

    @field_validator("embedding_model", "rerank_model")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        return _ensure_nonblank(value, "retrieval_override model")


class ProviderLegacyDefaultsConfig(StrictSchemaModel):
    """V3 Settings compatibility projection fields only (not a model catalog)."""

    vlm_model: str = ""
    embedding_model: str = ""
    rerank_model: str = ""


CapabilityName = Literal["vlm_caption", "embedding", "reranker", "chat"]


class ProviderEntryConfig(StrictSchemaModel):
    display_name: str
    kind: Literal["local", "cloud"]
    enabled: bool = True
    adapter: str
    base_url: str
    auth: ProviderAuthConfig
    timeout: ProviderTimeoutConfig = Field(default_factory=ProviderTimeoutConfig)
    retry: ProviderRetryConfig = Field(default_factory=ProviderRetryConfig)
    concurrency: ProviderConcurrencyConfig = Field(default_factory=ProviderConcurrencyConfig)
    supported_capabilities: list[CapabilityName] = Field(min_length=1)
    retrieval_override: CloudRetrievalOverrideConfig | None = None
    legacy_defaults: ProviderLegacyDefaultsConfig = Field(default_factory=ProviderLegacyDefaultsConfig)

    @field_validator("display_name", "adapter")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        return _ensure_nonblank(value, "provider display_name/adapter")

    @field_validator("supported_capabilities")
    @classmethod
    def _unique_capabilities(cls, value: list[CapabilityName]) -> list[CapabilityName]:
        if len(set(value)) != len(value):
            raise ValueError("supported_capabilities must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _validate_provider_urls(self) -> ProviderEntryConfig:
        require_https = self.kind == "cloud" and self.enabled
        self.base_url = validate_endpoint_url(self.base_url, require_https=require_https)
        if self.retrieval_override and self.retrieval_override.base_url:
            self.retrieval_override.base_url = validate_endpoint_url(
                self.retrieval_override.base_url,
                require_https=require_https,
            )
        return self


class ProvidersConfig(StrictSchemaModel):
    schema_version: str = CONFIG_SCHEMA_VERSION
    providers: dict[str, ProviderEntryConfig]

    @field_validator("schema_version")
    @classmethod
    def _version(cls, value: str) -> str:
        return _ensure_nonblank(value, "schema_version")

    @field_validator("providers")
    @classmethod
    def _validate_provider_ids(cls, value: dict[str, ProviderEntryConfig]) -> dict[str, ProviderEntryConfig]:
        if not value:
            raise ValueError("At least one provider must be configured")
        seen_lower: set[str] = set()
        for provider_id in value:
            if not _PROVIDER_ID_RE.fullmatch(provider_id):
                raise ValueError(f"Invalid provider ID '{provider_id}'")
            lowered = provider_id.lower()
            if lowered in seen_lower:
                raise ValueError(f"Duplicate provider ID '{provider_id}'")
            seen_lower.add(lowered)
        for required_id in ("local", "cloud"):
            if required_id not in value:
                raise ValueError(f"Required stable provider ID '{required_id}' is missing")
        return value


# ---------- Processing ----------


class UploadConfig(StrictSchemaModel):
    max_files_per_batch: int = Field(default=10, ge=1, le=200)
    max_file_size_mb: int = Field(default=50, ge=1, le=2048)
    read_chunk_bytes: int = Field(default=1048576, ge=65536, le=16777216)


class PipelineProcessingConfig(StrictSchemaModel):
    stage_timeout_seconds: float = Field(default=7200.0, gt=0.0, le=86400.0)

    @field_validator("stage_timeout_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        return _ensure_finite_positive(value, "processing.pipeline.stage_timeout_seconds")


class MinerUProcessingConfig(StrictSchemaModel):
    backend: str = "vlm-http-client"
    poll_interval_seconds: float = Field(default=3.0, gt=0.0, le=3600.0)
    task_timeout_seconds: float = Field(default=3600.0, gt=0.0, le=86400.0)
    max_concurrent: int = Field(default=1, ge=1, le=16)

    @field_validator("backend")
    @classmethod
    def _backend(cls, value: str) -> str:
        return _ensure_nonblank(value, "processing.mineru.backend")

    @field_validator("poll_interval_seconds", "task_timeout_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        return _ensure_finite_positive(value, "processing.mineru timeout/poll")

    @model_validator(mode="after")
    def _poll_lt_timeout(self) -> MinerUProcessingConfig:
        if self.poll_interval_seconds >= self.task_timeout_seconds:
            raise ValueError("processing.mineru.poll_interval_seconds must be less than task_timeout_seconds")
        return self


class WorkerProcessingConfig(StrictSchemaModel):
    lease_seconds: int = Field(default=90, ge=30, le=3600)
    heartbeat_interval_seconds: float = Field(default=30.0, gt=0.0, le=1800.0)
    poll_seconds: float = Field(default=5.0, ge=0.5, le=3600.0)
    max_attempts: int = Field(default=3, ge=1, le=20)
    retry_delay_seconds: int = Field(default=60, ge=0, le=86400)
    recovery_batch_limit: int = Field(default=100, ge=1, le=500)
    auto_index_retry_delay_seconds: int = Field(default=15, ge=1, le=3600)
    shutdown_grace_seconds: int = Field(default=4500, ge=10, le=86400)
    concurrency: int = Field(default=1, ge=1, le=1)

    @field_validator("poll_seconds", "heartbeat_interval_seconds")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("worker poll/heartbeat interval must be a finite positive number")
        return float(value)

    @model_validator(mode="after")
    def _validate_heartbeat_vs_lease(self) -> WorkerProcessingConfig:
        if self.heartbeat_interval_seconds > self.lease_seconds / 2.0:
            raise ValueError(
                "processing.worker.heartbeat_interval_seconds must be at most half of lease_seconds"
            )
        return self


class CaptionProcessingConfig(StrictSchemaModel):
    timeout_seconds: float = Field(default=180.0, gt=0.0, le=3600.0)
    max_concurrency: int = Field(default=3, ge=1, le=8)
    table_max_concurrency: int = Field(default=3, ge=1, le=8)
    max_retries: int = Field(default=2, ge=0, le=5)
    default_language: Literal["auto", "en", "zh"] = "auto"
    runtime_max_concurrency_cap: int = Field(default=8, ge=1, le=16)

    @field_validator("timeout_seconds")
    @classmethod
    def _positive(cls, value: float) -> float:
        return _ensure_finite_positive(value, "processing.caption.timeout_seconds")

    @model_validator(mode="after")
    def _validate_concurrency_caps(self) -> CaptionProcessingConfig:
        if self.max_concurrency > self.runtime_max_concurrency_cap:
            raise ValueError(
                "processing.caption.max_concurrency must not exceed runtime_max_concurrency_cap"
            )
        if self.table_max_concurrency > self.runtime_max_concurrency_cap:
            raise ValueError(
                "processing.caption.table_max_concurrency must not exceed runtime_max_concurrency_cap"
            )
        return self


class ChunkingProcessingConfig(StrictSchemaModel):
    version: Literal[
        "markdown-structure-v1.4",
        "markdown-structure-v1.3",
        "markdown-structure-v1.2",
        "markdown-structure-v1.1",
    ] = "markdown-structure-v1.4"
    max_chars: int = Field(default=1600, ge=200, le=20000)
    min_chars: int = Field(default=300, ge=0, le=19999)

    @model_validator(mode="after")
    def _min_lt_max(self) -> ChunkingProcessingConfig:
        if self.min_chars >= self.max_chars:
            raise ValueError("processing.chunking.min_chars must be less than max_chars")
        return self


class ProcessingConfig(StrictSchemaModel):
    schema_version: str = CONFIG_SCHEMA_VERSION
    execution_mode: Literal["legacy", "durable"] = "legacy"
    upload: UploadConfig = Field(default_factory=UploadConfig)
    pipeline: PipelineProcessingConfig = Field(default_factory=PipelineProcessingConfig)
    mineru: MinerUProcessingConfig = Field(default_factory=MinerUProcessingConfig)
    worker: WorkerProcessingConfig = Field(default_factory=WorkerProcessingConfig)
    caption: CaptionProcessingConfig = Field(default_factory=CaptionProcessingConfig)
    chunking: ChunkingProcessingConfig = Field(default_factory=ChunkingProcessingConfig)

    @field_validator("schema_version")
    @classmethod
    def _version(cls, value: str) -> str:
        return _ensure_nonblank(value, "schema_version")


# ---------- Retrieval ----------


class RetrievalProfileConfig(StrictSchemaModel):
    display_name: str
    provider_id: str

    @field_validator("display_name", "provider_id")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        return _ensure_nonblank(value, "retrieval profile")


class RetrievalEmbeddingConfig(StrictSchemaModel):
    batch_size: int = Field(default=4, ge=1, le=16)
    timeout_seconds: float = Field(default=90.0, ge=1.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=4)


class RetrievalVectorConfig(StrictSchemaModel):
    metric: Literal["COSINE", "IP", "L2"] = "COSINE"
    consistency_level: Literal["Strong", "Bounded", "Session", "Eventually"] = "Strong"


class RetrievalBM25Config(StrictSchemaModel):
    k1: float = Field(default=1.2, gt=0.0, le=10.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    max_query_terms: int = Field(default=128, ge=1, le=1024)


class RetrievalRRFConfig(StrictSchemaModel):
    k: int = Field(default=60, ge=1, le=200)
    max_candidates: int = Field(default=50, ge=1, le=500)


class RetrievalRerankerConfig(StrictSchemaModel):
    enabled_by_default: bool = False
    timeout_seconds: float = Field(default=90.0, gt=0.0, le=600.0)
    max_candidates: int = Field(default=50, ge=1, le=50)


class RetrievalSearchConfig(StrictSchemaModel):
    default_mode: Literal["vector", "keyword", "hybrid"] = "vector"
    candidate_top_k: int = Field(default=10, ge=1, le=200)
    keyword_top_k: int = Field(default=10, ge=1, le=200)
    final_top_k: int = Field(default=5, ge=1, le=100)
    max_candidate_top_k: int = Field(default=50, ge=1, le=200)
    max_keyword_top_k: int = Field(default=50, ge=1, le=200)
    max_final_top_k: int = Field(default=20, ge=1, le=100)
    max_query_chars: int = Field(default=8000, ge=100, le=32000)
    max_ready_indexes: int = Field(default=250, ge=1, le=1000)

    @model_validator(mode="after")
    def _validate_top_k(self) -> RetrievalSearchConfig:
        if self.candidate_top_k > self.max_candidate_top_k:
            raise ValueError("retrieval.search.candidate_top_k must not exceed max_candidate_top_k")
        if self.keyword_top_k > self.max_keyword_top_k:
            raise ValueError("retrieval.search.keyword_top_k must not exceed max_keyword_top_k")
        if self.final_top_k > self.max_final_top_k:
            raise ValueError("retrieval.search.final_top_k must not exceed max_final_top_k")
        if self.max_final_top_k > self.max_candidate_top_k:
            raise ValueError("retrieval.search.max_final_top_k must not exceed max_candidate_top_k")
        if self.max_final_top_k > self.max_keyword_top_k:
            raise ValueError("retrieval.search.max_final_top_k must not exceed max_keyword_top_k")
        if self.final_top_k > self.candidate_top_k:
            raise ValueError("retrieval.search.final_top_k must not exceed candidate_top_k")
        if self.final_top_k > self.keyword_top_k:
            raise ValueError("retrieval.search.final_top_k must not exceed keyword_top_k")
        return self


class RetrievalConfig(StrictSchemaModel):
    schema_version: str = CONFIG_SCHEMA_VERSION
    default_provider_id: str = "cloud"
    profiles: dict[str, RetrievalProfileConfig] = Field(default_factory=dict)
    embedding: RetrievalEmbeddingConfig = Field(default_factory=RetrievalEmbeddingConfig)
    vector: RetrievalVectorConfig = Field(default_factory=RetrievalVectorConfig)
    bm25: RetrievalBM25Config = Field(default_factory=RetrievalBM25Config)
    rrf: RetrievalRRFConfig = Field(default_factory=RetrievalRRFConfig)
    reranker: RetrievalRerankerConfig = Field(default_factory=RetrievalRerankerConfig)
    search: RetrievalSearchConfig = Field(default_factory=RetrievalSearchConfig)

    @field_validator("schema_version", "default_provider_id")
    @classmethod
    def _nonblank(cls, value: str) -> str:
        return _ensure_nonblank(value, "retrieval schema_version/default_provider_id")

    @model_validator(mode="after")
    def _validate_candidate_budgets(self) -> RetrievalConfig:
        if self.reranker.max_candidates > self.rrf.max_candidates:
            raise ValueError("retrieval.reranker.max_candidates must not exceed rrf.max_candidates")
        if self.search.final_top_k > self.rrf.max_candidates:
            raise ValueError("retrieval.search.final_top_k must not exceed rrf.max_candidates")
        return self


# ---------- Unified Root ----------


class V4Config(StrictSchemaModel):
    schema_version: str = CONFIG_SCHEMA_VERSION
    infrastructure: InfrastructureConfig
    providers: ProvidersConfig
    processing: ProcessingConfig
    retrieval: RetrievalConfig

    @model_validator(mode="after")
    def _validate_cross_references(self) -> V4Config:
        for domain_name, domain in (
            ("infrastructure", self.infrastructure),
            ("providers", self.providers),
            ("processing", self.processing),
            ("retrieval", self.retrieval),
        ):
            if domain.schema_version != self.schema_version:
                raise ValueError(
                    f"Schema version mismatch in {domain_name}: expected {self.schema_version}"
                )
        provider_ids = set(self.providers.providers.keys())
        if self.retrieval.default_provider_id not in provider_ids:
            raise ValueError(
                f"retrieval.default_provider_id '{self.retrieval.default_provider_id}' "
                "does not reference a configured provider"
            )
        for profile_name, profile in self.retrieval.profiles.items():
            if profile.provider_id not in provider_ids:
                raise ValueError(
                    f"retrieval.profiles.{profile_name}.provider_id '{profile.provider_id}' "
                    "does not reference a configured provider"
                )
        return self
