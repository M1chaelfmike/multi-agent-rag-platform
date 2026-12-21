"""The server-owned provider templates and their administrator input."""

from dataclasses import dataclass
import re
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from app.schemas.dynamic_configuration import Change, ConfigurationError, SettingsRecord


PROVIDER_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class ProviderTemplate:
    storage_name: str
    label: str
    adapter: str
    endpoint: str
    capabilities: tuple[str, ...]


ALL_MODEL_PURPOSES = ("chat", "vlm_caption", "embedding", "reranker")
PROVIDERS = {
    "local": ProviderTemplate("local", "Local LlamaSwap", "llama_swap", "", ALL_MODEL_PURPOSES),
    "cloud": ProviderTemplate("siliconflow", "SiliconFlow", "siliconflow", "https://api.siliconflow.cn/v1", ALL_MODEL_PURPOSES),
    "deepseek": ProviderTemplate("deepseek", "DeepSeek", "deepseek_chat", "https://api.deepseek.com", ("chat", "vlm_caption")),
    "dashscope": ProviderTemplate("dashscope", "Alibaba Cloud Model Studio / 阿里云百炼", "openai_compatible",
                                  "https://dashscope.aliyuncs.com/compatible-mode/v1", ALL_MODEL_PURPOSES),
}


_SHARED_HOSTS = {
    "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com",
    "dashscope-us.aliyuncs.com", "cn-hongkong.dashscope.aliyuncs.com",
}
_TRIAL_REGIONS = {"cn-beijing", "ap-southeast-1", "cn-hongkong"}
_WORKSPACE_REGIONS = _TRIAL_REGIONS | {"us-east-1", "ap-northeast-1", "eu-central-1"}


def valid_dashscope_endpoint(endpoint):
    url = urlsplit(str(endpoint))
    host = url.hostname
    if (url.scheme != "https" or not host or url.port not in (None, 443)
            or url.username is not None or url.query or url.fragment
            or url.path not in DashScopeSettings.base_paths):
        return False
    if host in _SHARED_HOSTS:
        return True
    workspace, _, suffix = host.partition(".")
    region, _, domain = suffix.partition(".")
    if domain != "maas.aliyuncs.com" or region not in _WORKSPACE_REGIONS:
        return False
    if workspace == "trial":
        return region in _TRIAL_REGIONS
    if workspace in {"token-plan", "coding-plan", "coding", "token", "tokenplan", "codingplan"}:
        return False
    return bool(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", workspace))


# Model-specific constraints, never a registration allowlist. Token limits
# are enforced by the service tokenizer, not approximated with characters.
# (default dimension, supported dimensions, maximum texts per request)
DASHSCOPE_EMBEDDINGS = {
    "qwen3.7-text-embedding": (1024, (256, 512, 768, 1024, 1536, 2048, 2560), 20),
    "qwen3.7-text-embedding-flash": (1024, (256, 512, 768, 1024), 20),
    "text-embedding-v4": (1024, (64, 128, 256, 512, 768, 1024, 1536, 2048), 10),
}


def dashscope_dimension(model, dimension):
    spec = DASHSCOPE_EMBEDDINGS.get(model)
    if dimension is None:
        return spec[0] if spec else None
    if type(dimension) is not int or not 1 <= dimension <= 65536 or (spec and dimension not in spec[1]):
        raise ValueError("DASHSCOPE_DIMENSION_INVALID")
    return dimension


def provider_config_id(provider):
    if provider not in PROVIDERS:
        raise ConfigurationError("PROVIDER_NOT_FOUND", 404)
    return f"provider.{PROVIDERS[provider].storage_name}"


class ProviderSettings(SettingsRecord):
    timeout_seconds: float = Field(default=90, ge=1, le=300, strict=True)


class DashScopeSettings(ProviderSettings):
    base_paths = frozenset({"/compatible-mode/v1", "/compatible-mode/v1/"})

    @field_validator("endpoint")
    @classmethod
    def ordinary_api(cls, value):
        if not valid_dashscope_endpoint(value):
            raise ValueError("Expected a Model Studio ordinary API endpoint")
        return value


class ProviderDraft(Change):
    settings: ProviderSettings
    impact_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
