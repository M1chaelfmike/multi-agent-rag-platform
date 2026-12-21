import json
import logging
import sys
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import Field, PrivateAttr, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    _provider_entries: Mapping[str, Any] = PrivateAttr(default_factory=dict)
    _provider_secrets: Mapping[str, SecretStr] = PrivateAttr(default_factory=dict)
    _managed_provider_revisions: dict[str, int] | None = PrivateAttr(default=None)
    _caption_adapter: str = PrivateAttr(default="")
    _caption_snapshot_locked: bool = PrivateAttr(default=False)
    CDP_RETRIEVAL_DEFAULT_PROVIDER: str = "cloud"

    # ---------- FastAPI ----------
    APP_NAME: str = "Complex Document Processor"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = Field(default=18181, ge=1, le=65535)

    # Browser-facing base URL for FastAPI-served Markdown assets.
    # Override with ASSET_BASE_URL in .env when running behind Docker,
    # a reverse proxy, or from another device.
    ASSET_BASE_URL: str = "http://127.0.0.1:18181"

    # ---------- Local storage ----------
    DATA_DIR: Path = PROJECT_ROOT / "data"

    MAX_FILES_PER_BATCH: int = Field(default=10, ge=1, le=200)
    MAX_FILE_SIZE_MB: int = Field(default=50, ge=1, le=2048)
    UPLOAD_READ_CHUNK_BYTES: int = Field(default=1048576, ge=65536, le=16777216)

    # ---------- Pipeline & MinerU ----------
    PIPELINE_STAGE_TIMEOUT_SECONDS: float = Field(default=7200.0, gt=0.0, le=86400.0)
    MINERU_API_BASE_URL: str = "http://127.0.0.1:18080"
    MINERU_BACKEND: str = "pipeline"
    MINERU_VLM_SERVER_URL: str = "http://127.0.0.1:19292"

    MINERU_POLL_INTERVAL_SECONDS: float = Field(default=3.0, gt=0, le=3600.0)
    MINERU_TASK_TIMEOUT_SECONDS: float = Field(default=900.0, gt=0, le=86400.0)
    MINERU_MAX_CONCURRENT: int = Field(default=1, ge=1, le=16)
    MINERU_HTTP_CONNECT_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0)
    MINERU_HTTP_READ_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0)
    MINERU_HTTP_WRITE_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0)
    MINERU_HTTP_POOL_TIMEOUT_SECONDS: float = Field(default=5.0, gt=0)

    # Cloud VLM provider
    VLM_API_BASE_URL: str = "https://api.siliconflow.cn/v1"
    VLM_API_KEY: SecretStr = SecretStr("")

    # ---------- llama.cpp / Llama-Swap ----------
    LLAMA_SWAP_BASE_URL: str = "http://127.0.0.1:19292/v1"

    VLM_MODEL: str = "qwen3.5-4b"
    VLM_TIMEOUT_SECONDS: float = Field(default=120.0, gt=0, le=3600.0)
    VLM_MAX_CONCURRENCY: int = 3
    VLM_TABLE_MAX_CONCURRENCY: int = Field(default=3, ge=1, le=8)
    VLM_RUNTIME_MAX_CONCURRENCY_CAP: int = Field(default=8, ge=1, le=16)
    VLM_MAX_RETRIES: int = Field(default=2, ge=0, le=5)

    # ---------- Worker runtime (process-level & enqueue defaults) ----------
    WORKER_LEASE_SECONDS: int = Field(default=90, ge=30, le=3600)
    WORKER_HEARTBEAT_INTERVAL_SECONDS: float = Field(default=30.0, gt=0.0, le=1800.0)
    WORKER_POLL_SECONDS: float = Field(default=5.0, ge=0.5, le=3600.0)
    WORKER_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=20)
    WORKER_RETRY_DELAY_SECONDS: int = Field(default=60, ge=0, le=86400)
    WORKER_RECOVERY_BATCH_LIMIT: int = Field(default=100, ge=1, le=500)
    WORKER_AUTO_INDEX_RETRY_DELAY_SECONDS: int = Field(default=15, ge=1, le=3600)
    WORKER_SHUTDOWN_GRACE_SECONDS: int = Field(default=4500, ge=10, le=86400)
    WORKER_CONCURRENCY: int = Field(default=1, ge=1, le=1)

    # ---------- Chunking defaults (participate in ChunkBuild identity) ----------
    CHUNKER_VERSION: Literal[
        "markdown-structure-v1.4",
        "markdown-structure-v1.3",
        "markdown-structure-v1.2",
        "markdown-structure-v1.1",
    ] = "markdown-structure-v1.4"
    CHUNK_MAX_CHARS: int = Field(default=1600, ge=200, le=20000)
    CHUNK_MIN_CHARS: int = Field(default=300, ge=0, le=19999)

    # ---------- Indexing & Retrieval business defaults ----------
    CDP_EMBEDDING_BATCH_SIZE: int = Field(default=4, ge=1, le=16)
    CDP_EMBEDDING_TIMEOUT_SECONDS: float = Field(default=90.0, ge=1.0, le=600.0)
    CDP_EMBEDDING_MAX_RETRIES: int = Field(default=2, ge=0, le=4)
    CDP_SEARCH_DEFAULT_MODE: Literal["vector", "keyword", "hybrid"] = "vector"
    CDP_SEARCH_CANDIDATE_TOP_K: int = Field(default=10, ge=1, le=200)
    CDP_SEARCH_KEYWORD_TOP_K: int = Field(default=10, ge=1, le=200)
    CDP_SEARCH_FINAL_TOP_K: int = Field(default=5, ge=1, le=100)
    CDP_SEARCH_MAX_CANDIDATE_TOP_K: int = Field(default=50, ge=1, le=200)
    CDP_SEARCH_MAX_KEYWORD_TOP_K: int = Field(default=50, ge=1, le=200)
    CDP_SEARCH_MAX_FINAL_TOP_K: int = Field(default=20, ge=1, le=100)
    CDP_SEARCH_MAX_QUERY_CHARS: int = Field(default=8000, ge=100, le=32000)
    CDP_SEARCH_MAX_READY_INDEXES: int = Field(default=250, ge=1, le=1000)
    CDP_RRF_K: int = Field(default=60, ge=1, le=200)
    CDP_RRF_MAX_CANDIDATES: int = Field(default=50, ge=1, le=500)
    CDP_RERANK_MAX_CANDIDATES: int = Field(default=50, ge=1, le=50)
    CDP_RERANK_TIMEOUT_SECONDS: float = Field(default=90.0, gt=0.0, le=600.0)

    # ---------- Logging ----------
    CDP_LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    CDP_LOG_FORMAT: Literal["text", "json"] = "text"

    EMBEDDING_MODEL: str = "qwen3-embedding-0.6b"
    RERANK_MODEL: str = "qwen3-reranker-0.6b"
    CDP_LOCAL_MODEL_API_KEY: SecretStr = SecretStr("")
    CDP_EMBEDDING_API_KEY: SecretStr = SecretStr("")
    CDP_MILVUS_URI: str = "http://127.0.0.1:19530"
    CDP_MILVUS_TOKEN: SecretStr = SecretStr("")
    CDP_MILVUS_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0, le=300.0)
    CDP_LOCAL_VLM_MODEL: str = "qwen3.5-4b"
    CDP_CLOUD_RETRIEVAL_URL: str = ""
    CDP_CLOUD_RETRIEVAL_API_KEY: SecretStr = SecretStr("")
    CDP_CLOUD_EMBEDDING_MODEL: str = "BAAI/bge-m3"
    CDP_CLOUD_EMBEDDING_DIM: int = Field(default=1024, ge=1, le=65536)
    CDP_CLOUD_RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    VLM_PROVIDER_ID: str = ""
    VLM_CONFIG_FINGERPRINT: str = ""
    VLM_PROMPT_VERSION: str = ""  # Pinned by a saved caption model snapshot.
    VLM_CAPTION_LANGUAGE: str = "auto"
    VLM_RECAPTION_SOURCE: str = ""

    # ---------- MinIO ----------
    MINIO_ENDPOINT: str = ""
    MINIO_SECURE: bool = False

    MINIO_ACCESS_KEY: SecretStr = SecretStr("")
    MINIO_SECRET_KEY: SecretStr = SecretStr("")

    MINIO_BUCKET: str = "complex-document-assets"
    MINIO_ORIGINALS_BUCKET: str = "cdp-originals"
    MINIO_ARTIFACTS_BUCKET: str = "cdp-artifacts"
    # MinIO's own public endpoint; distinct from ASSET_BASE_URL.
    MINIO_PUBLIC_BASE_URL: str = ""

    @model_validator(mode="after")
    def _validate_business_invariants(self) -> "Settings":
        if not 1 <= self.VLM_MAX_CONCURRENCY <= 8:
            raise ValueError("VLM_MAX_CONCURRENCY must be between 1 and 8")
        if self.MINERU_POLL_INTERVAL_SECONDS >= self.MINERU_TASK_TIMEOUT_SECONDS:
            raise ValueError("MINERU_POLL_INTERVAL_SECONDS must be less than MINERU_TASK_TIMEOUT_SECONDS")
        if self.WORKER_HEARTBEAT_INTERVAL_SECONDS > self.WORKER_LEASE_SECONDS / 2.0:
            raise ValueError("WORKER_HEARTBEAT_INTERVAL_SECONDS must be at most half of WORKER_LEASE_SECONDS")
        if self.CHUNK_MIN_CHARS >= self.CHUNK_MAX_CHARS:
            raise ValueError("CHUNK_MIN_CHARS must be less than CHUNK_MAX_CHARS")
        if self.CDP_SEARCH_CANDIDATE_TOP_K > self.CDP_SEARCH_MAX_CANDIDATE_TOP_K:
            raise ValueError("CDP_SEARCH_CANDIDATE_TOP_K must not exceed CDP_SEARCH_MAX_CANDIDATE_TOP_K")
        if self.CDP_SEARCH_KEYWORD_TOP_K > self.CDP_SEARCH_MAX_KEYWORD_TOP_K:
            raise ValueError("CDP_SEARCH_KEYWORD_TOP_K must not exceed CDP_SEARCH_MAX_KEYWORD_TOP_K")
        if self.CDP_SEARCH_FINAL_TOP_K > self.CDP_SEARCH_MAX_FINAL_TOP_K:
            raise ValueError("CDP_SEARCH_FINAL_TOP_K must not exceed CDP_SEARCH_MAX_FINAL_TOP_K")
        if self.CDP_SEARCH_MAX_FINAL_TOP_K > self.CDP_SEARCH_MAX_CANDIDATE_TOP_K:
            raise ValueError("CDP_SEARCH_MAX_FINAL_TOP_K must not exceed CDP_SEARCH_MAX_CANDIDATE_TOP_K")
        if self.CDP_SEARCH_MAX_FINAL_TOP_K > self.CDP_SEARCH_MAX_KEYWORD_TOP_K:
            raise ValueError("CDP_SEARCH_MAX_FINAL_TOP_K must not exceed CDP_SEARCH_MAX_KEYWORD_TOP_K")
        if self.CDP_SEARCH_FINAL_TOP_K > self.CDP_SEARCH_CANDIDATE_TOP_K:
            raise ValueError("CDP_SEARCH_FINAL_TOP_K must not exceed CDP_SEARCH_CANDIDATE_TOP_K")
        if self.CDP_SEARCH_FINAL_TOP_K > self.CDP_SEARCH_KEYWORD_TOP_K:
            raise ValueError("CDP_SEARCH_FINAL_TOP_K must not exceed CDP_SEARCH_KEYWORD_TOP_K")
        if self.CDP_RERANK_MAX_CANDIDATES > self.CDP_RRF_MAX_CANDIDATES:
            raise ValueError("CDP_RERANK_MAX_CANDIDATES must not exceed CDP_RRF_MAX_CANDIDATES")
        return self

    # ---------- Local data directories ----------
    @property
    def upload_dir(self) -> Path:
        return self.DATA_DIR / "uploads"

    @property
    def mineru_dir(self) -> Path:
        return self.DATA_DIR / "mineru"

    @property
    def output_dir(self) -> Path:
        return self.DATA_DIR / "outputs"

    @property
    def task_dir(self) -> Path:
        return self.DATA_DIR / "tasks"


@lru_cache(maxsize=1)
def get_config_bundle():
    from app.core.config_loader import load_config

    return load_config()


@lru_cache(maxsize=1)
def _deployment_settings() -> Settings:
    from app.core.config_loader import is_yaml_mode_enabled

    if not is_yaml_mode_enabled():
        return Settings()
    return get_config_bundle().settings


scoped_runtime_settings = ContextVar("scoped_runtime_settings", default=None)


def get_settings() -> Settings:
    current = scoped_runtime_settings.get()
    return current if current is not None else _deployment_settings()


get_settings.cache_clear = _deployment_settings.cache_clear


def get_config_summary(
    role: str = "general",
    *,
    role_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from app.core.config_summary import build_config_summary
    from app.db.bootstrap_runtime import current_bundle

    return build_config_summary(
        current_bundle(),
        role=role,  # type: ignore[arg-type]
        role_context=role_context,
    )


def clear_config_caches() -> None:
    """Clear all cached settings/configuration bundles (intended for tests and reloads)."""
    from app.db.settings import get_database_config_bundle, get_database_settings

    get_settings.cache_clear()
    get_config_bundle.cache_clear()
    get_database_settings.cache_clear()
    get_database_config_bundle.cache_clear()


class _JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "level": record.levelname,
            "logger": record.name,
            "message": super().format(record),
        }, ensure_ascii=False)


def configure_logging(settings: Settings | None = None) -> int:
    """Apply the configured level and format to the application logger on stdout."""
    cfg = settings or get_settings()
    level = getattr(logging, cfg.CDP_LOG_LEVEL)
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    handler = next((handler for handler in app_logger.handlers if handler.name == "cdp-stdout"), None)
    if handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.name = "cdp-stdout"
        app_logger.addHandler(handler)
    formatter = (
        _JsonLogFormatter() if cfg.CDP_LOG_FORMAT == "json"
        else logging.Formatter("%(levelname)s:%(name)s:%(message)s")
    )
    handler.setFormatter(formatter)
    app_logger.propagate = False
    return level
