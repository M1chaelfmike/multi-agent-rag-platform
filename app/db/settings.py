"""Dedicated database settings; leaves the existing app.core.config unchanged.

The project already uses Pydantic Settings and an .env file.  Keeping the DB
configuration in this independent module allows the current seven-stage
pipeline to continue running without a PostgreSQL dependency at startup.
"""

from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ALLOW_CUSTOM_DATABASE: ContextVar[bool] = ContextVar("_allow_custom_database", default=False)


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    DATABASE_HOST: str = "127.0.0.1"
    DATABASE_PORT: int = Field(default=5432, ge=1, le=65535)
    DATABASE_NAME: str = Field(default="document_rag", pattern=r"^[A-Za-z_][A-Za-z0-9_-]{0,62}$")
    DATABASE_USER: str = "cdp_app"
    DATABASE_PASSWORD: SecretStr = SecretStr("")
    DATABASE_SSL_MODE: Literal["", "disable", "allow", "prefer", "require", "verify-ca", "verify-full"] = ""
    DATABASE_POOL_SIZE: int = Field(default=3, ge=1, le=20)
    DATABASE_MAX_OVERFLOW: int = Field(default=2, ge=0, le=20)
    DATABASE_POOL_TIMEOUT_SECONDS: int = Field(default=10, ge=1, le=120)
    DATABASE_CONNECT_TIMEOUT_SECONDS: int = Field(default=5, ge=1, le=60)

    @field_validator("DATABASE_NAME")
    @classmethod
    def ensure_allowed_database_name(cls, value: str) -> str:
        if not _ALLOW_CUSTOM_DATABASE.get() and value != "document_rag":
            raise ValueError("Legacy DatabaseSettings only permits 'document_rag'")
        return value

    @classmethod
    def from_bootstrap(cls, **kwargs) -> "DatabaseSettings":
        token = _ALLOW_CUSTOM_DATABASE.set(True)
        try:
            return cls(_env_file=None, **kwargs)
        finally:
            _ALLOW_CUSTOM_DATABASE.reset(token)

    @field_validator("DATABASE_HOST", "DATABASE_USER")
    @classmethod
    def ensure_nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Database host and user must not be blank")
        return value

    def validate_credentials(self) -> None:
        if not self.DATABASE_PASSWORD.get_secret_value():
            raise ValueError("DATABASE_PASSWORD is missing in the project .env")

    def build_url(self) -> URL:
        """URL.create escapes special characters in passwords correctly."""
        self.validate_credentials()
        return URL.create(
            "postgresql+asyncpg",
            username=self.DATABASE_USER,
            password=self.DATABASE_PASSWORD.get_secret_value(),
            host=self.DATABASE_HOST,
            port=self.DATABASE_PORT,
            database=self.DATABASE_NAME,
        )

    def build_connect_args(self) -> dict[str, object]:
        args: dict[str, object] = {"timeout": self.DATABASE_CONNECT_TIMEOUT_SECONDS}
        if self.DATABASE_SSL_MODE:
            args["ssl"] = self.DATABASE_SSL_MODE
        return args

    def masked_dsn(self) -> str:
        """Sanitized DSN string suitable for diagnostics (never exposes password)."""
        url = URL.create(
            "postgresql+asyncpg",
            username=self.DATABASE_USER,
            password="***" if self.DATABASE_PASSWORD.get_secret_value() else None,
            host=self.DATABASE_HOST,
            port=self.DATABASE_PORT,
            database=self.DATABASE_NAME,
        )
        return url.render_as_string(hide_password=True)

    def safe_summary(self) -> dict:
        """Public diagnostics: never serialize or log database credentials."""
        return {
            "host": self.DATABASE_HOST,
            "port": self.DATABASE_PORT,
            "database": self.DATABASE_NAME,
            "user": self.DATABASE_USER,
            "ssl_mode": self.DATABASE_SSL_MODE or "default",
            "password_configured": bool(self.DATABASE_PASSWORD.get_secret_value()),
        }


@lru_cache(maxsize=1)
def get_database_config_bundle():
    from app.core.config_loader import load_database_config

    return load_database_config()


@lru_cache(maxsize=1)
def get_database_settings() -> DatabaseSettings:
    from app.core.config_loader import is_yaml_mode_enabled, load_database_config
    from app.db.bootstrap_runtime import bootstrap_store

    store = bootstrap_store()
    if store.managed:
        from app.db.bootstrap_store import BootstrapError

        pair = store.load()
        if pair is None:
            raise BootstrapError("SETUP_REQUIRED")
        target, password = pair
        return target.database_settings(password)
    if not is_yaml_mode_enabled():
        return DatabaseSettings()
    return load_database_config().database_settings


def get_database_config_summary() -> dict:
    from app.core.config_summary import build_database_config_summary

    return build_database_config_summary(get_database_config_bundle())
