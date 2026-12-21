from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class IdentitySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CDP_IDENTITY_", frozen=True)
    browser_session_only: bool = False
    session_seconds: int = Field(default=900, ge=60, le=3600)
    login_limit: int = Field(default=10, ge=1, le=60)


@lru_cache
def identity_settings():
    return IdentitySettings()
