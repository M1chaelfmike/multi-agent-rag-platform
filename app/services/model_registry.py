"""Server-owned model catalog, purpose probes, and credential-free snapshots."""
from __future__ import annotations

import asyncio
import base64
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256
from html import unescape
from functools import lru_cache
import json
import logging
import math
import re
import secrets
import struct
import time
import zlib
from uuid import UUID

import httpx
from pydantic import SecretStr

from app.schemas.providers import DASHSCOPE_EMBEDDINGS, dashscope_dimension
from app.services.p5_index_preflight import validate_service_uri
from app.services.provider_retry import retry_after

PROBE_LOGGER = logging.getLogger("cdp.model_probe")


class ModelError(ValueError):
    pass


def fingerprint(value: dict) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Model:
    provider: str
    model: str
    purpose: str
    adapter: str
    endpoint: str
    token: SecretStr
    dimension: int | None = None
    default: bool = False
    paired_reranker: str | None = None
    context_tokens: int | None = None
    deprecated: bool = False
    registry_id: UUID | None = None
    metadata: dict | None = None
    timeout_seconds: float = 90
    max_retries: int = 1
    slots: int = 1
    verify_once: bool = False
    provider_revision: int | None = None
    # Ephemeral, server-issued admission; never part of persisted snapshots.
    vision_admission: str | None = field(default=None, repr=False, compare=False)

    def snapshot(self) -> dict:
        value = dict(provider=self.provider, model=self.model, purpose=self.purpose,
                     adapter=self.adapter, endpoint=self.endpoint, dimension=self.dimension)
        return {**value, "fingerprint": fingerprint(value)}

    def task_snapshot(self) -> dict:
        value = self.snapshot()
        if self.registry_id is None:
            return value
        metadata = self.metadata or {}
        identity = {"schema_version": 2, "registry_id": str(self.registry_id),
                    "provider": self.provider, "model": self.model, "purpose": self.purpose,
                    "dimension": self.dimension, "model_revision": metadata.get("model_revision"),
                    "vector_contract": metadata.get("vector_contract")}
        return {**value, "registry_id": str(self.registry_id), "semantic_version": 2,
                "semantic_fingerprint": fingerprint(identity)}


def embedding_binding_snapshot(model: Model) -> dict:
    snapshot = model.task_snapshot()
    if model.purpose != "embedding" or model.registry_id is None:
        raise ModelError("KB_EMBEDDING_REGISTRY_ID_REQUIRED")
    return {**snapshot, "fingerprint_version": 2, "transport_fingerprint": snapshot["fingerprint"],
            "fingerprint": snapshot["semantic_fingerprint"]}


SILICONFLOW_URL = "https://api.siliconflow.cn/v1"
# BGE-large shares the standard BGE reranker. Pro has its own explicit pair.
SILICONFLOW_PAIRS = (
    ("BAAI/bge-m3", 1024, "BAAI/bge-reranker-v2-m3", 8192),
    ("Pro/BAAI/bge-m3", 1024, "Pro/BAAI/bge-reranker-v2-m3", 8192),
    ("BAAI/bge-large-zh-v1.5", 1024, "BAAI/bge-reranker-v2-m3", 512),
    ("BAAI/bge-large-en-v1.5", 1024, "BAAI/bge-reranker-v2-m3", 512),
    ("Qwen/Qwen3-Embedding-0.6B", 1024, "Qwen/Qwen3-Reranker-0.6B", 32768),
    ("Qwen/Qwen3-Embedding-4B", 2560, "Qwen/Qwen3-Reranker-4B", 32768),
    ("Qwen/Qwen3-Embedding-8B", 4096, "Qwen/Qwen3-Reranker-8B", 32768),
    ("Qwen/Qwen3-VL-Embedding-8B", 4096, "Qwen/Qwen3-VL-Reranker-8B", 32768),
)


def cloud_retrieval_models(settings, endpoint: str, token: SecretStr) -> tuple[Model, ...]:
    if endpoint != SILICONFLOW_URL:
        return (
            Model("cloud", settings.CDP_CLOUD_EMBEDDING_MODEL, "embedding", "openai_embedding", endpoint, token,
                  settings.CDP_CLOUD_EMBEDDING_DIM, default=True, paired_reranker=settings.CDP_CLOUD_RERANK_MODEL),
            Model("cloud", settings.CDP_CLOUD_RERANK_MODEL, "reranker", "siliconflow_rerank", endpoint, token),
        )
    default = settings.CDP_CLOUD_EMBEDDING_MODEL
    if default not in {entry[0] for entry in SILICONFLOW_PAIRS}:
        default = SILICONFLOW_PAIRS[0][0]
    embeddings = tuple(
        Model("cloud", name, "embedding", "openai_embedding", endpoint, token, dimension,
              default=name == default, paired_reranker=ranker, context_tokens=context)
        for name, dimension, ranker, context in SILICONFLOW_PAIRS
    )
    rankers = tuple(
        Model("cloud", ranker, "reranker", "siliconflow_rerank", endpoint, token)
        for ranker in dict.fromkeys(entry[2] for entry in SILICONFLOW_PAIRS)
    )
    return embeddings + rankers + (
        Model("cloud", "netease-youdao/bce-embedding-base_v1", "embedding", "openai_embedding", endpoint,
              token, 768, paired_reranker="netease-youdao/bce-reranker-base_v1", context_tokens=512,
              deprecated=True),
        Model("cloud", "netease-youdao/bce-reranker-base_v1", "reranker", "siliconflow_rerank", endpoint,
              token, deprecated=True),
    )


def catalog(settings) -> tuple[Model, ...]:
    local = settings.LLAMA_SWAP_BASE_URL.rstrip("/")
    caption_url = settings.VLM_API_BASE_URL.rstrip("/")
    cloud = settings.CDP_CLOUD_RETRIEVAL_URL.rstrip("/") or caption_url
    local_key = settings.CDP_LOCAL_MODEL_API_KEY
    embedding_key = settings.CDP_EMBEDDING_API_KEY if settings.CDP_EMBEDDING_API_KEY else local_key
    cloud_key = (settings.CDP_CLOUD_RETRIEVAL_API_KEY
                 if settings.CDP_CLOUD_RETRIEVAL_URL else settings.VLM_API_KEY)
    return (
        Model("local", settings.CDP_LOCAL_VLM_MODEL, "vlm_caption", "llama_cpp", local, local_key),
        Model("cloud", settings.VLM_MODEL, "vlm_caption", "openai_vision", caption_url, settings.VLM_API_KEY,
              default=True),
        Model("local", "qwen3-embedding-0.6b", "embedding", "openai_embedding", local, embedding_key, 1024,
              default=True, paired_reranker="qwen3-reranker-0.6b"),
        Model("local", "bge-m3", "embedding", "openai_embedding", local, embedding_key, 1024,
              paired_reranker="bge-reranker-v2-m3"),
        Model("local", "bge-reranker-v2-m3", "reranker", "llama_cpp_rerank", local, local_key, default=True),
        Model("local", "qwen3-reranker-0.6b", "reranker", "llama_cpp_rerank", local, local_key),
    ) + cloud_retrieval_models(settings, cloud, cloud_key)


_CAPABILITY_ADAPTERS = {
    "llama_swap": {"chat": "llama_cpp", "vlm_caption": "llama_cpp", "embedding": "openai_embedding", "reranker": "llama_cpp_rerank"},
    "siliconflow": {"chat": "openai_vision", "vlm_caption": "openai_vision", "embedding": "openai_embedding", "reranker": "siliconflow_rerank"},
    "openai_compatible": {"chat": "openai_vision", "vlm_caption": "openai_vision"},
    "deepseek_chat": {"chat": "deepseek_chat", "vlm_caption": "deepseek_chat"},
}


def legacy_pair(settings, provider: str, model_id: str) -> str | None:
    return next((item.paired_reranker for item in catalog(settings)
                 if (item.provider, item.purpose, item.model) == (provider, "embedding", model_id)), None)


def describe_providers(settings) -> dict[str, dict]:
    if settings._provider_entries:
        return {pid: {"id": pid, "display_name": entry.display_name, "kind": entry.kind,
                      "enabled": entry.enabled, "adapter": entry.adapter,
                      "capabilities": list(entry.supported_capabilities)}
                for pid, entry in settings._provider_entries.items()}
    return {pid: {"id": pid, "display_name": name, "kind": pid, "enabled": True,
                  "adapter": adapter, "capabilities": list(_CAPABILITY_ADAPTERS[adapter])}
            for pid, name, adapter in (("local", "Local LlamaSwap", "llama_swap"),
                                        ("cloud", "SiliconFlow", "siliconflow"))}


def capability_adapter(settings, provider: str, purpose: str) -> tuple[dict, str]:
    info = describe_providers(settings).get(provider)
    if not info:
        raise ModelError("PROVIDER_NOT_FOUND")
    adapter = _CAPABILITY_ADAPTERS.get(info["adapter"], {}).get(purpose)
    if provider == "dashscope" and info["adapter"] == "openai_compatible":
        adapter = {"embedding": "openai_embedding", "reranker": "dashscope_rerank"}.get(purpose, adapter)
    if purpose not in info["capabilities"] or not adapter:
        raise ModelError("PROVIDER_CAPABILITY_UNSUPPORTED")
    return info, adapter


def provider_model(settings, provider: str, purpose: str, model_id: str, *,
                   dimension=None, registry_id=None, metadata=None, allow_disabled=False,
                   historical_projection=False) -> Model:
    from app.db.bootstrap_runtime import bootstrap_store

    revisions = getattr(settings, "_managed_provider_revisions", None)
    if revisions is None and bootstrap_store().managed and not historical_projection:
        raise ModelError("PROVIDER_CONFIGURATION_REQUIRED")
    info, adapter = capability_adapter(settings, provider, purpose)
    if not info["enabled"] and not allow_disabled:
        raise ModelError("PROVIDER_DISABLED")
    entry = settings._provider_entries.get(provider)
    if provider == "dashscope" and entry is None:
        raise ModelError("PROVIDER_CONFIGURATION_REQUIRED")
    budget = {
        "chat": (120, 0),
        "vlm_caption": (120, 2),
        "embedding": (90, 2),
        "reranker": (getattr(settings, "CDP_RERANK_TIMEOUT_SECONDS", 90.0), 1),
    }[purpose]
    slots = 1 if info["kind"] == "local" else 4
    optional = info["kind"] == "local"
    if entry is not None:
        optional = entry.auth.optional
        prefix = f"providers.{provider}"
        secret_values = settings._provider_secrets
        endpoint, token = entry.base_url, secret_values.get(f"{prefix}.auth", SecretStr(""))
        if provider != "dashscope" and purpose == "embedding":
            token = secret_values.get(f"{prefix}.embedding_auth") or token
        if (provider != "dashscope" and purpose in {"embedding", "reranker"}
                and entry.retrieval_override and entry.retrieval_override.base_url):
            endpoint = entry.retrieval_override.base_url
            token = secret_values.get(f"{prefix}.retrieval_override.auth", SecretStr(""))
        capability = "caption" if purpose == "vlm_caption" else purpose
        budget = (getattr(entry.timeout, f"{capability}_seconds"),
                  getattr(entry.retry, f"{capability}_max_retries"))
        slots = entry.concurrency.registry_slots_per_process
    elif provider == "local":
        endpoint, token = settings.LLAMA_SWAP_BASE_URL, settings.CDP_LOCAL_MODEL_API_KEY
        if purpose == "embedding":
            token = settings.CDP_EMBEDDING_API_KEY or token
    elif purpose in {"embedding", "reranker"} and settings.CDP_CLOUD_RETRIEVAL_URL:
        endpoint, token = settings.CDP_CLOUD_RETRIEVAL_URL, settings.CDP_CLOUD_RETRIEVAL_API_KEY
    else:
        endpoint, token = settings.VLM_API_BASE_URL, settings.VLM_API_KEY
    if not endpoint or (not optional and not token):
        raise ModelError("PROVIDER_NOT_CONFIGURED")
    from app.services.provider_transport import ConfigurationError, authorize

    try:
        if provider == "dashscope":
            authorize(provider, endpoint)
        else:
            validate_service_uri(endpoint, allow_api_path=True)
    except (ValueError, ConfigurationError):
        raise ModelError("PROVIDER_ENDPOINT_INVALID") from None
    if info["kind"] == "cloud" and not endpoint.startswith("https://"):
        raise ModelError("CLOUD_PROVIDER_REQUIRES_HTTPS")
    return Model(provider, model_id, purpose, adapter, endpoint.rstrip("/"), token, dimension,
                 registry_id=registry_id, metadata=metadata, timeout_seconds=budget[0],
                 max_retries=budget[1], slots=slots, provider_revision=revisions.get(provider) if revisions is not None else None,
                 paired_reranker=legacy_pair(settings, provider, model_id) if purpose == "embedding" else None)


def select_model(settings, purpose: str, provider: str, model_id: str, *, historical_projection=False) -> Model:
    model = next((item for item in catalog(settings)
                  if (item.purpose, item.provider, item.model) == (purpose, provider, model_id)), None)
    if model is None or not model.model:
        raise ModelError("MODEL_NOT_ALLOWED_FOR_PURPOSE")
    if model.deprecated:
        raise ModelError("MODEL_DEPRECATED")
    transport = provider_model(settings, provider, purpose, model_id, dimension=model.dimension,
                               historical_projection=historical_projection)
    return replace(transport, default=model.default, context_tokens=model.context_tokens,
                   paired_reranker=model.paired_reranker)


def resolve_snapshot(settings, snapshot: dict, purpose: str) -> Model:
    if snapshot["purpose"] != purpose:
        raise ModelError("MODEL_SNAPSHOT_PURPOSE_MISMATCH")
    model = select_model(settings, purpose, snapshot["provider"], snapshot["model"])
    if any(snapshot.get(key) != value for key, value in model.snapshot().items()):
        raise ModelError("MODEL_SNAPSHOT_CONFIGURATION_CHANGED")
    return model


def select_paired_reranker(settings, bound: dict | None, provider: str, model_id: str) -> Model:
    if bound is None:
        raise ValueError("SEARCH_RERANKER_REQUIRES_READY_INDEX")
    embedding = resolve_snapshot(settings, bound, "embedding")
    if (provider, model_id) != (embedding.provider, embedding.paired_reranker):
        raise ValueError("SEARCH_RERANKER_PAIR_MISMATCH")
    return select_model(settings, "reranker", provider, model_id)


def public_snapshot(snapshot: dict | None) -> dict | None:
    if snapshot is None:
        return None
    fields = ("provider", "model", "purpose", "adapter", "dimension", "fingerprint", "registry_id",
              "semantic_version", "semantic_fingerprint", "fingerprint_version", "prompt_version", "prompt_parameters",
              "concurrency", "retries", "timeout", "caption_language", "regenerated_from_run_id")
    return {key: snapshot[key] for key in fields if key in snapshot}


# Explicit historical fallback defaults when an older persisted caption snapshot
# predates S5 task-level execution fields. Never mutates the stored snapshot.
LEGACY_CAPTION_SNAPSHOT_DEFAULTS = {
    "concurrency": 3,
    "retries": 2,
    "timeout": 180.0,
    "caption_language": "auto",
}


def effective_caption_concurrency(settings, *, requested: int, provider_id: str = "") -> tuple[int, int]:
    """Compute effective in-flight caption concurrency without mutating task snapshots.

    Returns (effective_concurrency, runtime_cap). Process-level safety limits and
    provider-level caption_per_document caps cannot be bypassed by historical
    snapshots or user request parameters.
    """
    if isinstance(requested, bool) or not isinstance(requested, int) or not 1 <= requested <= 8:
        raise ValueError("VLM_MAX_CONCURRENCY must be an integer between 1 and 8")
    runtime_cap = int(getattr(settings, "VLM_RUNTIME_MAX_CONCURRENCY_CAP", 8))
    if runtime_cap < 1:
        raise ValueError("VLM_RUNTIME_MAX_CONCURRENCY_CAP must be >= 1")
    provider_entries = getattr(settings, "_provider_entries", None) or {}
    pid = provider_id or str(getattr(settings, "VLM_PROVIDER_ID", "") or "")
    entry = provider_entries.get(pid) if pid else None
    if entry is not None and getattr(entry, "concurrency", None) is not None:
        provider_cap = int(entry.concurrency.caption_per_document)
        if provider_cap >= 1:
            runtime_cap = min(runtime_cap, provider_cap)
    return max(1, min(requested, runtime_cap)), runtime_cap


def caption_snapshot(model: Model, settings, concurrency: int | None = None, retries: int | None = None) -> dict:
    from app.services.vlm_caption_service import B4_PROMPT_VERSION, B4_REQUEST_PARAMETERS

    default_language = str(getattr(settings, "VLM_CAPTION_LANGUAGE", "auto") or "auto")
    snapshot = {
        **model.task_snapshot(),
        "prompt_version": B4_PROMPT_VERSION,
        "prompt_parameters": fingerprint(B4_REQUEST_PARAMETERS),
        "concurrency": settings.VLM_MAX_CONCURRENCY if concurrency is None else concurrency,
        "retries": settings.VLM_MAX_RETRIES if retries is None else retries,
        "timeout": settings.VLM_TIMEOUT_SECONDS,
    }
    if default_language != "auto":
        snapshot["caption_language"] = default_language
    return snapshot


def caption_settings(settings, snapshot: dict, *, model: Model | None = None):
    from app.services.vlm_caption_service import B4_LEGACY_PROMPT_VERSION, B4_PROMPT_VERSION, B4_REQUEST_PARAMETERS

    model = model or resolve_snapshot(settings, snapshot, "vlm_caption")
    prompt_version = snapshot["prompt_version"]
    language = snapshot.get("caption_language", LEGACY_CAPTION_SNAPSHOT_DEFAULTS["caption_language"])
    if (prompt_version not in {B4_LEGACY_PROMPT_VERSION, B4_PROMPT_VERSION}
            or snapshot["prompt_parameters"] != fingerprint(B4_REQUEST_PARAMETERS)
            or language not in {"auto", "en", "zh"}):
        raise ModelError("MODEL_SNAPSHOT_PROMPT_VERSION_CHANGED")
    # Historical snapshots missing execution fields fall back deterministically
    # to LEGACY_CAPTION_SNAPSHOT_DEFAULTS rather than drifting with new process defaults.
    concurrency = snapshot.get("concurrency")
    if concurrency is None:
        concurrency = LEGACY_CAPTION_SNAPSHOT_DEFAULTS["concurrency"]
    retries = snapshot.get("retries")
    if retries is None:
        retries = LEGACY_CAPTION_SNAPSHOT_DEFAULTS["retries"]
    timeout = snapshot.get("timeout")
    if timeout is None:
        timeout = LEGACY_CAPTION_SNAPSHOT_DEFAULTS["timeout"]
    run_settings = settings.model_copy(update={
        "VLM_API_BASE_URL": model.endpoint, "VLM_API_KEY": model.token,
        "VLM_MODEL": model.model, "VLM_PROVIDER_ID": model.provider,
        "VLM_CONFIG_FINGERPRINT": fingerprint(snapshot),
        "VLM_PROMPT_VERSION": prompt_version,
        "VLM_CAPTION_LANGUAGE": language,
        "VLM_RECAPTION_SOURCE": snapshot.get("regenerated_from_run_id", ""),
        "VLM_MAX_CONCURRENCY": int(concurrency),
        "VLM_MAX_RETRIES": int(retries),
        "VLM_TIMEOUT_SECONDS": float(timeout),
    })
    run_settings._provider_entries = getattr(settings, "_provider_entries", {})
    run_settings._provider_secrets = getattr(settings, "_provider_secrets", {})
    run_settings._caption_adapter = model.adapter
    run_settings._caption_snapshot_locked = True
    return run_settings


@lru_cache(maxsize=64)
def _registry_slots(loop, provider: str, count: int):
    return asyncio.Semaphore(count)


def bearer_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"} if token else {}

_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
_registry_usage = defaultdict(lambda: {
    "requests": 0, "success": 0, "failures": 0, "timeouts": 0, "retries": 0, "cancelled": 0, "total_ms": 0.0,
    "verify_requests": 0, "business_requests": 0,
})
_api_clients: dict[asyncio.AbstractEventLoop, httpx.AsyncClient] = {}


@asynccontextmanager
async def model_http_lifespan():
    loop = asyncio.get_running_loop()
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
        _api_clients[loop] = client
        try:
            yield
        finally:
            del _api_clients[loop]


@asynccontextmanager
async def model_http_client():
    from app.services.provider_transport import model_transport

    transport = model_transport()
    if transport is not None:
        async with httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False) as managed:
            yield managed
        return
    client = _api_clients.get(asyncio.get_running_loop())
    if client is not None:
        yield client
    else:
        async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as standalone:
            yield standalone


def registry_observations() -> list[dict]:
    return [{"provider": provider, "model": model, "purpose": purpose, **values,
             "average_ms": round(values["total_ms"] / values["requests"], 2)}
            for (provider, model, purpose), values in sorted(_registry_usage.items()) if values["requests"]]


def record_stream_usage(model: Model, *, status: str, elapsed_ms: float, usage: dict | None = None) -> None:
    observations = _registry_usage[model.provider, model.model, model.purpose]
    observations["requests"] += 1
    observations["verify_requests" if model.verify_once else "business_requests"] += 1
    observations["total_ms"] += max(0.0, elapsed_ms)
    if status == "success":
        observations["success"] += 1
        if isinstance(usage, dict):
            for key in _TOKEN_FIELDS:
                value = usage.get(key)
                if type(value) is int and value >= 0:
                    observations[key] = observations.get(key, 0) + value
    elif status == "cancelled":
        observations["cancelled"] += 1
    elif status == "timeout":
        observations["timeouts"] += 1
        observations["failures"] += 1
    else:
        observations["failures"] += 1


def _log_capability_probe(model: Model, *, request_id: UUID | None, status: str, latency_ms: float,
                          usage: dict | None = None, error_code: str | None = None) -> None:
    PROBE_LOGGER.info(
        "model_probe_call %s",
        json.dumps(
            {
                "provider_id": model.provider,
                "model_id": str(model.registry_id) if model.registry_id else None,
                "model": model.model,
                "capability": model.purpose,
                "feature": None,
                "binding_key": f"{model.purpose}_probe",
                "request_id": str(request_id) if request_id else None,
                "trace_id": f"verify:{request_id}" if request_id else None,
                "status": status,
                "latency_ms": round(latency_ms, 2),
                "usage": usage or {},
                "error_code": error_code,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
    )


def model_url(model, route):
    if model.provider != "dashscope":
        return f"{model.endpoint}/{route}"
    from app.services.provider_transport import ConfigurationError, dashscope_url

    try:
        return dashscope_url(model.endpoint, route, model.model)
    except (ConfigurationError, ValueError):
        raise ModelError("PROVIDER_MODEL_ROUTE_INVALID") from None


def dashscope_embedding_payload(name, texts, dimension):
    spec = DASHSCOPE_EMBEDDINGS.get(name)
    if isinstance(texts, str):
        texts = [texts]
    if (not isinstance(texts, list) or not texts or (spec and len(texts) > spec[2])
            or any(not isinstance(text, str) or not text.strip() for text in texts)):
        raise ModelError("P5_EMBEDDING_INVALID_BATCH")
    try:
        expected = dashscope_dimension(name, dimension)
    except ValueError:
        raise ModelError("DASHSCOPE_DIMENSION_INVALID") from None
    payload = {"model": name, "input": texts, "encoding_format": "float"}
    if dimension is not None:
        payload["dimensions"] = expected
    return payload


def check_dashscope_response(result):
    if (not isinstance(result, dict) or result.get("error") is not None
            or result.get("code") is not None or result.get("success") is False):
        raise ModelError("PROVIDER_RESPONSE_INVALID")


async def post_model(model: Model, route: str, payload: dict, timeout: float) -> dict:
    from app.services.model_calls import call_context
    with call_context():
        return await _post_attempts(model, route, payload, timeout)


async def _post_attempts(model, route, payload, timeout):
    from app.services.model_egress import require_target
    from app.services.model_attempt import attempt as observe, collect_attempts, model_fields
    from uuid import uuid4
    batch_id = uuid4()
    url = model_url(model, route)
    headers = bearer_headers(model.token.get_secret_value())
    observations = _registry_usage[model.provider, model.model, model.purpose]
    try:
        slots = _registry_slots(asyncio.get_running_loop(), model.provider, model.slots)
        async with collect_attempts() as pending, asyncio.timeout(timeout) as deadline, slots:
            async with model_http_client() as client:
                max_retries = 0 if model.verify_once else model.max_retries
                for attempt in range(max_retries + 1):
                    observations["requests"] += 1
                    observations["verify_requests" if model.verify_once else "business_requests"] += 1
                    observations["retries"] += int(attempt > 0)
                    started = time.perf_counter()
                    try:
                        # Explicit construction keeps the shared client cookie jar out of provider requests.
                        request = httpx.Request("POST", url, headers=headers, json=payload,
                                                extensions={"timeout": httpx.Timeout(timeout).as_dict()})
                        require_target(model.provider, model.endpoint)
                        async with observe(**model_fields(model), retry_count=attempt, pending=pending) as metric:
                            metric["batch_id"] = batch_id
                            response = await client.send(request)
                            if response.status_code != 200:
                                metric["error"] = f"PROVIDER_HTTP_{response.status_code}"
                            client.cookies.clear()
                            if response.status_code == 200:
                                result = response.json()
                                if model.provider == "dashscope":
                                    check_dashscope_response(result)
                                if not isinstance(result, dict):
                                    raise ModelError("PROVIDER_RESPONSE_INVALID")
                                usage = metric["usage"] = result.get("usage")
                                if isinstance(usage, dict):
                                    for key in _TOKEN_FIELDS:
                                        value = usage.get(key)
                                        if type(value) is int and value >= 0:
                                            observations[key] = observations.get(key, 0) + value
                                observations["success"] += 1
                                return result
                    except asyncio.CancelledError:
                        if deadline.expired():
                            observations["timeouts"] += 1
                            observations["failures"] += 1
                        else:
                            observations["cancelled"] += 1
                        raise
                    except httpx.TimeoutException:
                        observations["timeouts"] += 1
                        observations["failures"] += 1
                        raise
                    except Exception:
                        observations["failures"] += 1
                        raise
                    finally:
                        observations["total_ms"] += (time.perf_counter() - started) * 1000
                    observations["failures"] += 1
                    wait = max(0.5, retry_after(response.headers.get("Retry-After")))
                    if attempt >= max_retries or response.status_code not in {429, 500, 502, 503, 504} or wait > 8:
                        raise ModelError(f"PROVIDER_HTTP_{response.status_code}")
                    await asyncio.sleep(wait)
    except (TimeoutError, httpx.TimeoutException):
        raise ModelError("PROVIDER_TIMEOUT") from None
    except httpx.RequestError:
        raise ModelError("PROVIDER_UNREACHABLE") from None
    except (json.JSONDecodeError, UnicodeError):
        raise ModelError("PROVIDER_RESPONSE_INVALID") from None


def validate_reranking(payload: dict, count: int) -> list[tuple[int, float]]:
    rows = payload.get("results")
    if not isinstance(rows, list) or len(rows) != count:
        raise ModelError("RERANK_RESULT_COUNT_INVALID")
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ModelError("RERANK_RESULT_INVALID")
        index, score = row.get("index"), row.get("relevance_score")
        if type(index) is not int or not 0 <= index < count or index in result:
            raise ModelError("RERANK_RESULT_INDEX_INVALID")
        try:
            finite = type(score) in (int, float) and math.isfinite(score)
        except OverflowError:
            finite = False
        if not finite:
            raise ModelError("RERANK_RESULT_SCORE_INVALID")
        result[index] = float(score)
    return sorted(result.items(), key=lambda item: (-item[1], item[0]))


async def rerank(
    model: Model,
    query: str,
    documents: list[str],
    timeout: float | None = None,
    *,
    max_candidates: int = 50,
) -> list[tuple[int, float]]:
    effective_max = min(int(max_candidates), 50)
    if model.purpose != "reranker" or effective_max < 1 or not 1 <= len(documents) <= effective_max:
        raise ModelError("RERANK_REQUEST_INVALID")
    payload = {"model": model.model, "query": query, "documents": documents, "top_n": len(documents)}
    if model.provider == "dashscope" and model.adapter == "dashscope_rerank":
        if not isinstance(query, str) or not query.strip() or any(
            not isinstance(doc, str) or not doc.strip() for doc in documents
        ):
            raise ModelError("RERANK_REQUEST_INVALID")
        payload["return_documents"] = False
    elif model.adapter == "siliconflow_rerank":
        payload["return_documents"] = False
    elif model.adapter == "llama_cpp_rerank":
        payload["documents"] = local_rerank_inputs(query, documents)
    else:
        raise ModelError("RERANK_ADAPTER_UNSUPPORTED")
    data = await post_model(model, "rerank", payload, timeout or model.timeout_seconds)
    ranked = validate_reranking(data, len(documents))
    if model.provider == "dashscope" and any(not 0 <= score <= 1 for _, score in ranked):
        raise ModelError("RERANK_RESULT_SCORE_INVALID")
    return ranked


def local_rerank_inputs(query: str, documents: list[str]) -> list[str]:
    # The deployed llama.cpp rerankers use a 512-token microbatch per pair.
    # A conservative UTF-8 budget leaves room for templates and special tokens.
    query_size = len(query.encode("utf-8"))
    if query_size > 320:
        raise ModelError("LOCAL_RERANK_QUERY_EXCEEDS_PAIR_LIMIT")
    budget = 448 - query_size
    inputs = []
    for document in documents:
        text = re.sub(r"</?(?:table|caption|thead|tbody|tfoot|tr|td|th|br)\b[^>]*>", " ", document, flags=re.I)
        text = " ".join(unescape(text).split()) or document
        inputs.append(text.encode("utf-8")[:budget].decode("utf-8", errors="ignore"))
    return inputs


def vision_probe_image() -> tuple[str, str]:
    name, rgb = secrets.choice((("red", b"\xff\0\0"), ("blue", b"\0\0\xff"),
                                ("green", b"\0\xff\0"), ("yellow", b"\xff\xff\0")))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    pixels = zlib.compress((b"\0" + rgb * 256) * 256)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", pixels) + chunk(b"IEND", b""))
    return name, "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def model_status(model: Model) -> dict:
    if model.deprecated:
        return {"status": "deprecated", "error": "MODEL_DEPRECATED"}
    status = "disabled" if not model.endpoint or (model.provider == "cloud" and not model.token) else "unchecked"
    return {"status": status, "error": None}


async def verify_capability(model: Model, *, request_id: UUID | None = None,
                            telemetry: dict | None = None) -> int | None:
    """Send one explicit verification request, using the unified protocol adapter."""
    from app.services.p5_vector_index import validate_embedding_batch

    model = replace(model, verify_once=True)
    if model.purpose == "embedding":
        started = time.perf_counter()
        usage: dict = {}
        err: str | None = None
        if telemetry is not None:
            telemetry["request_count"] = int(telemetry.get("request_count", 0)) + 1
            telemetry["probe_version"] = "embedding_v1"
        try:
            texts = ["Cardiac rhythm", "Optical lens"]
            payload = {"model": model.model, "input": texts, "encoding_format": "float"}
            if model.provider == "dashscope":
                payload = dashscope_embedding_payload(model.model, texts, model.dimension)
            data = await post_model(model, "embeddings", payload, model.timeout_seconds)
            if isinstance(data.get("usage"), dict):
                usage = {k: v for k, v in data["usage"].items() if k in _TOKEN_FIELDS and type(v) is int and v >= 0}
                if telemetry is not None and usage:
                    telemetry["usage"] = usage
            try:
                values = data["data"][0]["embedding"]
                if not isinstance(values, list) or not 1 <= len(values) <= 65536:
                    raise ValueError("P5_EMBEDDING_BATCH_DIMENSION_MISMATCH")
                expected = (dashscope_dimension(model.model, model.dimension)
                            if model.provider == "dashscope" else None)
                vectors = validate_embedding_batch(data, 2, expected or len(values))
            except (IndexError, KeyError, TypeError):
                raise ModelError("P5_EMBEDDING_BATCH_FORMAT_INVALID") from None
            except ValueError as exc:
                raise ModelError(str(exc)) from None
            if any(not any(v != 0.0 for v in vec) for vec in vectors):
                raise ModelError("P5_EMBEDDING_VECTOR_ZERO")
            return len(values)
        except ModelError as exc:
            err = str(exc)
            raise
        finally:
            _log_capability_probe(
                model,
                request_id=request_id,
                status="failed" if err else "success",
                latency_ms=(time.perf_counter() - started) * 1000,
                usage=usage,
                error_code=err,
            )
    if model.purpose == "reranker":
        started = time.perf_counter()
        err = None
        if telemetry is not None:
            telemetry["request_count"] = int(telemetry.get("request_count", 0)) + 1
            telemetry["probe_version"] = "reranker_v1"
        try:
            ranked = await rerank(model, "electrocardiogram", ["ECG measures heart rhythm", "A camera uses lenses"])
            if len(ranked) != 2 or ranked[0][0] != 0 or ranked[0][1] <= ranked[1][1]:
                raise ModelError("RERANK_PROBE_ORDER_INVALID")
            return None
        except ModelError as exc:
            err = str(exc)
            raise
        finally:
            _log_capability_probe(
                model,
                request_id=request_id,
                status="failed" if err else "success",
                latency_ms=(time.perf_counter() - started) * 1000,
                error_code=err,
            )
    if model.purpose == "chat":
        from app.services.chat_gateway import (
            _record_probe_telemetry, invoke_chat, should_disable_thinking_for_probe, probe_temperature,
        )
        from app.schemas.chat import GenerationOptions, InvocationContext, Message

        metadata = model.metadata or {}
        parameters = metadata.get("generation_parameters")
        max_tokens = min(128, metadata.get("max_output_tokens", 384000))
        thinking = "disabled" if should_disable_thinking_for_probe(model) else None
        options = GenerationOptions(
            max_tokens=max_tokens if (parameters is None or "max_tokens" in parameters) else None,
            thinking=thinking, temperature=probe_temperature(model, thinking),
        )
        ctx = InvocationContext(
            request_id=request_id,
            trace_id=f"verify:{request_id}" if request_id else None,
            binding_key="chat_probe",
        )
        _record_probe_telemetry(telemetry, requests=1, extra={"probe_version": "chat_v2"})
        result = await invoke_chat(
            model,
            [Message(role="user", content="Reply with the single word OK.")],
            options,
            ctx,
        )
        _record_probe_telemetry(telemetry, usage=result.usage)
        if result.finish_reason == "length":
            raise ModelError("CHAT_OUTPUT_TRUNCATED")
        text = (result.content or "").strip()
        if not text:
            raise ModelError("CHAT_OUTPUT_EMPTY")
        if not re.search(r"\bOK\b", text, re.IGNORECASE) or len(text) > 64:
            raise ModelError("CHAT_PROBE_ANSWER_MISMATCH")
        return None
    if model.purpose != "vlm_caption":
        raise ModelError("MODEL_PURPOSE_NOT_IMPLEMENTED")
    from app.services.chat_gateway import invoke_vlm_probe

    expected, image_url = vision_probe_image()
    answer, _finish, _usage = await invoke_vlm_probe(
        model,
        "Which color fills the image? Reply with only the English color word.",
        image_url,
        request_id=request_id,
        telemetry=telemetry,
    )
    if not re.search(rf"\b{expected}\b", answer.strip().lower()):
        raise ModelError("VISION_PROBE_COLOR_MISMATCH")
    return None
