"""The service catalog is the write allowlist for dynamic configuration."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, ClassVar, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, SecretStr, StrictBool, field_validator


class ConfigurationError(RuntimeError):
    def __init__(self, code: str, status: int = 503):
        super().__init__(code)
        self.status = status


class CredentialKind(StrEnum):
    API_KEY = "api_key"
    PASSWORD = "password"
    ACCESS_KEY = "access_key"
    SECRET_KEY = "secret_key"
    TOKEN = "token"


@dataclass(frozen=True)
class Definition:
    namespace: str
    slots: tuple[tuple[str, CredentialKind], ...]
    required: frozenset[str] = frozenset()
    https: bool = False


DEFINITIONS = {
    "infrastructure.minio": Definition("infrastructure", (("access_key", CredentialKind.ACCESS_KEY),
                                                         ("secret_key", CredentialKind.SECRET_KEY)),
                                       frozenset({"access_key", "secret_key"})),
    "infrastructure.milvus": Definition("infrastructure", (("token", CredentialKind.TOKEN),)),
    "infrastructure.mineru": Definition("infrastructure", (("token", CredentialKind.TOKEN),)),
    "provider.local": Definition("provider", (("api_key", CredentialKind.API_KEY),)),
    "provider.siliconflow": Definition("provider", (("api_key", CredentialKind.API_KEY),), frozenset({"api_key"}), https=True),
    "provider.dashscope": Definition("provider", (("api_key", CredentialKind.API_KEY),), frozenset({"api_key"}), https=True),
    "provider.deepseek": Definition("provider", (("api_key", CredentialKind.API_KEY),), frozenset({"api_key"}), https=True),
}


def definition(config_id: str) -> Definition:
    try:
        return DEFINITIONS[config_id]
    except KeyError:
        raise ConfigurationError("CONFIGURATION_ID_UNKNOWN", 404) from None


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True, frozen=True)


class SettingsRecord(Contract):
    base_paths: ClassVar = frozenset({"/", "/v1"})
    endpoint: AnyHttpUrl
    enabled: StrictBool = False

    @field_validator("endpoint")
    @classmethod
    def safe_endpoint(cls, value: AnyHttpUrl) -> AnyHttpUrl:
        # S2 only stores the base endpoint. Restrict the path as well as URI
        # credentials and query fragments so history cannot retain embedded keys.
        if (len(str(value)) > 512 or value.username is not None or value.password is not None
                or value.query is not None or value.fragment is not None or value.path not in cls.base_paths):
            raise ValueError("Expected an HTTP base endpoint")
        return value


class Keep(Contract):
    action: Literal["KEEP"]


class Replace(Contract):
    action: Literal["REPLACE"]
    value: SecretStr = Field(min_length=1, max_length=4096)

    @field_validator("value")
    @classmethod
    def nonblank(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("Credential is empty")
        return value


class Clear(Contract):
    action: Literal["CLEAR"]


CredentialAction = Annotated[Keep | Replace | Clear, Field(discriminator="action")]


class Change(Contract):
    expected_revision: int = Field(strict=True, ge=0, lt=2**63 - 1)
    credentials: dict[str, CredentialAction] = Field(default_factory=dict, max_length=4)


class Save(Change):
    settings: SettingsRecord


class Restore(Change):
    source_revision: int = Field(strict=True, gt=0, lt=2**63)


class ConfigurationReference(Contract):
    config_id: str
    schema_version: int
    revision: int
