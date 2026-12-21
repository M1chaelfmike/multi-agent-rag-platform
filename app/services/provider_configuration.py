"""Provider configuration, impact checks and operation-scoped resolution."""

import asyncio
from dataclasses import dataclass, field, replace
import logging
from contextlib import asynccontextmanager
from contextvars import ContextVar
import json

import httpx
from pydantic import SecretStr
from sqlalchemy import text

from app.core.config_schema import (
    ProviderAuthConfig, ProviderConcurrencyConfig, ProviderEntryConfig, ProviderTimeoutConfig,
)
from app.db.bootstrap_runtime import bootstrap_store
from app.schemas.dynamic_configuration import ConfigurationError
from app.schemas.providers import PROVIDERS, PROVIDER_SCHEMA_VERSION, provider_config_id
from app.services.dynamic_configuration import get_dynamic_configuration
from app.services.model_registry import bearer_headers, fingerprint
from app.services.provider_transport import (
    ProviderAsyncTransport, authorize, destination_policy, provider_endpoints,
)


active_providers = ContextVar("active_providers", default=None)


def parse_candidate(provider, settings):
    normalized = settings.model_copy(update={"endpoint": type(settings.endpoint)(
        str(settings.endpoint).rstrip("/") + ("/v1" if provider != "deepseek" and settings.endpoint.path == "/" else "")
    )})
    authorize(provider, normalized.endpoint)
    return normalized


_DASHSCOPE_PAGE_LIMIT = 50
_DASHSCOPE_LIST_REGIONS = {"cn-beijing", "ap-southeast-1", "cn-hongkong", "ap-northeast-1", "eu-central-1"}


async def _fetch_models(client, url, key):
    async with client.stream("GET", url, headers=bearer_headers(key)) as response:
        status = response.status_code
        if status != 200:
            code = {401: "PROVIDER_AUTH_FAILED", 403: "PROVIDER_PERMISSION_DENIED",
                    404: "PROVIDER_MODELS_ROUTE_MISSING", 429: "PROVIDER_RATE_LIMITED"}.get(status)
            if code is None:
                code = "PROVIDER_REDIRECT_DENIED" if 300 <= status < 400 else "PROVIDER_UPSTREAM_FAILED"
            raise ConfigurationError(code, 422)
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > 2 * 1024 * 1024:
                raise ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422)
            body.extend(chunk)
        payload = json.loads(body)
    return payload


def _dashscope_page(payload, number, size):
    invalid = ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422)
    if not isinstance(payload, dict) or type(payload.get("success")) is not bool:
        raise invalid
    if any(k not in payload or (payload[k] is not None and not isinstance(payload[k], str))
           for k in ("code", "message")):
        raise invalid
    if "request_id" in payload and not isinstance(payload["request_id"], str):
        raise invalid
    if not payload["success"]:
        # Never expose upstream error text or echo credentials.
        raise ConfigurationError("PROVIDER_UPSTREAM_FAILED", 422)
    if payload["code"] is not None or payload["message"] is not None:
        raise invalid
    output = payload.get("output")
    if not isinstance(output, dict) or any(type(output.get(k)) is not int for k in ("total", "page_no", "page_size")):
        raise invalid
    rows, total = output.get("models"), output["total"]
    if (output["page_no"] != number or output["page_size"] != size or total < 0 or
            not isinstance(rows, list) or len(rows) != min(size, total - (number - 1) * size)):
        raise invalid
    ids = []
    for row in rows:
        name = row.get("model") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise invalid
        ids.append(name)
    return ids, total


async def _dashscope_models(client, host, key, discover):
    # Only after destination_policy has validated the complete chat endpoint.
    workspace, _, suffix = host.partition(".")
    region, _, domain = suffix.partition(".")
    if host != "dashscope-us.aliyuncs.com" and (
        workspace == "trial" or region not in _DASHSCOPE_LIST_REGIONS or domain != "maas.aliyuncs.com"
    ):
        raise ConfigurationError("PROVIDER_MODELS_ROUTE_MISSING", 422)
    size = 20 if discover else 1
    seen = {}
    expected = None
    for number in range(1, _DASHSCOPE_PAGE_LIMIT + 1):
        url = f"https://{host}/api/v1/models?page_no={number}&page_size={size}"
        ids, total = _dashscope_page(await _fetch_models(client, url, key), number, size)
        if not discover:
            return {"http_status": 200, "model_count": total, "authenticated": True}
        if expected is not None and total != expected:
            raise ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422)
        expected = total
        for name in ids:
            if name in seen:
                raise ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422)
            seen[name] = None
        if len(seen) == total:
            return list(seen)
    raise ConfigurationError("PROVIDER_MODELS_PAGE_LIMIT", 422)


async def discover_dashscope_models(settings, credentials):
    """Explicit read-only discovery. Never register models or infer capabilities."""
    return await _query_models("dashscope", settings, credentials, discover=True)


async def discover_models(provider):
    if provider not in PROVIDERS:
        raise ConfigurationError("PROVIDER_NOT_FOUND", 404)
    record = await get_dynamic_configuration().resolve(provider_config_id(provider))
    if record.reference.schema_version != PROVIDER_SCHEMA_VERSION:
        raise ConfigurationError("CONFIGURATION_VERSION_UNSUPPORTED")
    ids = await _query_models(provider, record.settings, record.credentials, discover=True)
    key = record.credentials.get("api_key", SecretStr("")).get_secret_value()
    if any(not value.isprintable() or not 1 <= len(value) <= 200 or value != value.strip()
           or (key and key in value) or "://" in value or "bearer " in value.lower() for value in ids):
        raise ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422)
    return list(dict.fromkeys(ids))


async def probe(provider, settings, credentials):
    return await _query_models(provider, settings, credentials, discover=False)


async def _query_models(provider, settings, credentials, *, discover):
    target, networks = destination_policy(provider, settings.endpoint)
    key = credentials.get("api_key", SecretStr("")).get_secret_value()
    if (provider != "local" and not key) or (key and (not key.isascii() or any(c.isspace() for c in key))):
        raise ConfigurationError("PROVIDER_CREDENTIAL_INVALID", 422)
    try:
        async with asyncio.timeout(10), httpx.AsyncClient(
            trust_env=False, follow_redirects=False, transport=ProviderAsyncTransport({target: networks}),
            timeout=min(getattr(settings, "timeout_seconds", 90), 8),
        ) as client:
            if provider == "dashscope":
                return await _dashscope_models(client, target[1], key, discover)
            url = f"{str(settings.endpoint).rstrip('/')}/models"
            payload = await _fetch_models(client, url, key)
        models = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(models, list) or any(not isinstance(item, dict) or not isinstance(item.get("id"), str)
                                               for item in models):
            raise ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422)
        if discover:
            return [item["id"] for item in models]
        return {"http_status": 200, "model_count": len(models), "authenticated": bool(key)}
    except (TimeoutError, httpx.TimeoutException):
        raise ConfigurationError("PROVIDER_TIMEOUT", 422) from None
    except (ValueError, UnicodeError):
        raise ConfigurationError("PROVIDER_MODELS_RESPONSE_INVALID", 422) from None
    except httpx.RequestError as exc:
        cause = str(exc).lower()
        code = "PROVIDER_TLS_FAILED" if any(term in cause for term in ("ssl", "certificate", "tls")) else "PROVIDER_NETWORK_UNREACHABLE"
        raise ConfigurationError(code, 422) from None


async def provider_reachable(model, checked):
    """Check only the queued task's provider, once per scan, without inference."""
    if model.provider_revision is None:
        return True
    identity = (model.provider, model.provider_revision)
    if identity not in checked:
        checked[identity] = False
        try:
            current = await get_dynamic_configuration().resolve(provider_config_id(model.provider))
            if current.reference.revision == model.provider_revision:
                await probe(model.provider, current.settings, current.credentials)
                checked[identity] = True
        except ConfigurationError:
            # Leave the task untouched until a later scan sees a healthy dependency.
            return False
    return checked[identity]


async def summarize(provider):
    result = await get_dynamic_configuration().read(provider_config_id(provider))
    template = PROVIDERS[provider]
    supported = result["schema_version"] == PROVIDER_SCHEMA_VERSION
    settings = result["settings"] or {"endpoint": template.endpoint, "enabled": False, "timeout_seconds": 90}
    state = "enabled" if supported and settings["enabled"] else "disabled" if result["revision"] else "unconfigured"
    return {**result, "id": provider, "display_name": template.label, "adapter": template.adapter,
            "state": state, "settings": {**settings, "enabled": state == "enabled",
                                        "timeout_seconds": settings.get("timeout_seconds", 90)}}


def critical_change(before, candidate):
    endpoint_changed = bool(before and str(candidate.endpoint) != before.get("endpoint"))
    disabling = bool(before.get("enabled") and not candidate.enabled)
    return endpoint_changed, disabling


async def affected_bindings(conn, provider, revision, before, candidate):
    from app.services.model_availability import compute_disable_impact

    endpoint_changed, disabling = critical_change(before, candidate)
    if not endpoint_changed and not disabling:
        return {"required": False}
    rows = (await conn.execute(text("SELECT * FROM model_registry WHERE provider_id=:provider ORDER BY id"),
                              {"provider": provider})).mappings().all()
    counts = {"models": len(rows), "bound_knowledge_bases": 0, "active_vector_indexes": 0,
              "active_processing_runs": 0, "active_index_jobs": 0, "active_rebuild_jobs": 0,
              "pending_auto_index_requests": 0, "global_default_slots": 0}
    digests = []
    for row in rows:
        impact = await compute_disable_impact(conn, row)
        digests.append(impact["impact_digest"])
        for name in counts.keys() & impact["counts"].keys():
            counts[name] += impact["counts"][name]
        counts["global_default_slots"] += len(impact["global_default_slots"])
    profiles = (await conn.execute(text("""
        SELECT p.id FROM agent_node_model_profiles p JOIN model_registry m ON p.model_id=m.id
        WHERE m.provider_id=:provider ORDER BY p.id
    """), {"provider": provider})).scalars().all()
    counts["workflow_bindings"] = len(profiles)
    blocked = endpoint_changed and any(counts[k] for k in (
        "active_vector_indexes", "active_processing_runs", "active_index_jobs", "active_rebuild_jobs", "pending_auto_index_requests",
    ))
    digest = fingerprint({"provider": provider, "revision": revision, "candidate": candidate.model_dump(mode="json"),
                          "models": digests, "profiles": [str(profile) for profile in profiles]})
    return {"required": True, "blocked": blocked, "impact_digest": digest, "counts": counts,
            "model_reverification_required": endpoint_changed}


def save_policy(provider, draft):
    async def policy(conn, candidate, before, old_schema):
        from app.services.infrastructure_configuration import STORAGE_GUARD

        endpoint_changed, _ = critical_change(before, candidate)
        if endpoint_changed and not (await conn.execute(
            text("SELECT pg_try_advisory_xact_lock(:key)"), {"key": STORAGE_GUARD},
        )).scalar_one():
            raise ConfigurationError("PROVIDER_CHANGE_BUSY", 409)
        impact = await affected_bindings(conn, provider, draft.expected_revision, before, candidate)
        if impact.get("blocked"):
            raise ConfigurationError("PROVIDER_ENDPOINT_IN_USE", 409)
        if impact["required"] and impact["impact_digest"] != draft.impact_digest:
            raise ConfigurationError("PROVIDER_IMPACT_CONFIRMATION_REQUIRED", 409)
    return policy


async def capture_settings(base, *, db=None):
    service_ids = {provider: provider_config_id(provider) for provider in PROVIDERS}
    resolved = await get_dynamic_configuration().resolve_many(service_ids.values(), db=db)
    empty = SecretStr("")
    scoped = base.model_copy(update={
        "LLAMA_SWAP_BASE_URL": "", "VLM_API_BASE_URL": "", "CDP_CLOUD_RETRIEVAL_URL": "",
        "CDP_LOCAL_MODEL_API_KEY": empty, "VLM_API_KEY": empty, "CDP_CLOUD_RETRIEVAL_API_KEY": empty,
        "CDP_EMBEDDING_API_KEY": empty, "DEEPSEEK_API_KEY": empty,
    })
    entries, secrets, policies, revisions = {}, {}, {}, {}
    for provider, template in PROVIDERS.items():
        config = resolved[service_ids[provider]]
        ready = not isinstance(config, ConfigurationError) and config.reference.schema_version == PROVIDER_SCHEMA_VERSION
        if ready:
            endpoint = str(config.settings.endpoint).rstrip("/")
            try:
                target, networks = destination_policy(provider, endpoint)
            except ConfigurationError:
                ready = False
            else:
                if target not in policies or policies[target] is None:
                    policies[target] = networks
                secrets[f"providers.{provider}.auth"] = config.credentials.get("api_key", empty)
                revisions[provider] = config.reference.revision
        timeout = config.settings.timeout_seconds if ready else 90
        entries[provider] = ProviderEntryConfig.model_construct(
            display_name=template.label, kind="local" if provider == "local" else "cloud",
            enabled=ready, adapter=template.adapter, base_url=endpoint if ready else template.endpoint,
            auth=ProviderAuthConfig(secret_ref="CDP_DYNAMIC_PROVIDER_KEY", optional=provider == "local"),
            timeout=ProviderTimeoutConfig(chat_seconds=timeout, caption_seconds=timeout, embedding_seconds=timeout,
                                          reranker_seconds=timeout),
            concurrency=ProviderConcurrencyConfig(registry_slots_per_process=1 if provider == "local" else 4),
            supported_capabilities=list(template.capabilities),
        )
    scoped._provider_entries, scoped._provider_secrets = entries, secrets
    scoped._managed_provider_revisions = revisions
    return scoped, policies


@asynccontextmanager
async def provider_operation(*, fresh=False, db=None):
    from app.core.config import get_settings, scoped_runtime_settings

    if not bootstrap_store().managed or (active_providers.get() is not None and not fresh):
        yield get_settings()
        return
    scoped, policies = await capture_settings(get_settings(), db=db)
    settings_token = active_providers.set(scoped)
    runtime_token = scoped_runtime_settings.set(scoped)
    transport_token = provider_endpoints.set(policies)
    try:
        yield scoped
    finally:
        provider_endpoints.reset(transport_token)
        scoped_runtime_settings.reset(runtime_token)
        active_providers.reset(settings_token)


@dataclass(frozen=True)
class ExecutionProvider:
    provider: str
    endpoint: str
    revision: int
    configured_timeout: float
    timeout: float
    key: SecretStr = field(repr=False)
    policies: dict = field(repr=False)
    registry_model_id: str | None = None

    def transport(self):
        return ProviderAsyncTransport(self.policies)


async def execution_provider(provider, capability):
    """Capture one enabled record, bound credential and authorized route per operation."""
    provider = "cloud" if provider == "siliconflow" else provider
    if provider not in PROVIDERS or capability not in PROVIDERS[provider].capabilities:
        raise ConfigurationError("PROVIDER_CAPABILITY_UNSUPPORTED")
    if capability == "vlm_caption" and provider not in {"local", "cloud", "dashscope", "deepseek"}:
        raise ConfigurationError("VLM_ADAPTER_UNSUPPORTED")
    if capability in {"embedding", "reranker"} and provider != "cloud":
        raise ConfigurationError("PROVIDER_ADAPTER_UNSUPPORTED")
    try:
        config = await get_dynamic_configuration().resolve(provider_config_id(provider))
        if config.reference.schema_version != PROVIDER_SCHEMA_VERSION:
            raise ConfigurationError("CONFIGURATION_VERSION_UNSUPPORTED")
        endpoint = str(config.settings.endpoint).rstrip("/")
        from app.services.model_egress import require_target
        require_target(provider, endpoint)
        target, networks = destination_policy(provider, endpoint)
        if capability in {"embedding", "reranker"} and endpoint != PROVIDERS["cloud"].endpoint:
            raise ConfigurationError("PROVIDER_ENDPOINT_UNSUPPORTED")
        key = config.credentials.get("api_key") or SecretStr("")
        if provider != "local" and not key.get_secret_value().strip():
            raise ConfigurationError("PROVIDER_CREDENTIAL_UNAVAILABLE")
        value = key.get_secret_value()
        if not value.isascii() or any(ch.isspace() or not ch.isprintable() for ch in value):
            raise ConfigurationError("PROVIDER_CREDENTIAL_INVALID")
        configured = float(config.settings.timeout_seconds)
        cap = {"embedding": 120, "reranker": 90, "vlm_caption": 240}[capability]
        effective = min(configured, cap)
        if effective < configured:
            logging.getLogger(__name__).info(
                "provider=%s capability=%s configured_timeout=%s effective_timeout=%s",
                provider, capability, configured, effective,
            )
        return ExecutionProvider(provider, endpoint, config.reference.revision,
                                 configured, effective, key, {target: networks})
    except ConfigurationError:
        raise
    except Exception:
        raise ConfigurationError("PROVIDER_CONFIGURATION_UNAVAILABLE") from None


async def embedding_execution(config):
    """Match the selected immutable space, never the current default."""
    from app.services.embedding_profile import compute_spec_for_computation
    from app.services.document_management import enabled_embeddings

    if config.provider not in {"cloud", "siliconflow"} or not compute_spec_for_computation(config):
        raise ConfigurationError("EMBEDDING_CONTRACT_UNSUPPORTED")
    selected = (config.extra_options or {}).get("registry_model_id")
    async with get_dynamic_configuration()._transaction() as conn:
        candidates = await enabled_embeddings(conn)
    compatible = [
        item for item in candidates
        if (not selected or str(item.extra_options["registry_model_id"]) == str(selected))
        and (item.provider, item.model, item.identity, item.revision, item.metric, item.target_space)
        == ("siliconflow", config.model, config.identity, config.revision, config.metric, config.target_space)
        and config.dimension <= item.extra_options["native_dimension"]
    ]
    if len(compatible) != 1:
        raise ConfigurationError("EMBEDDING_MODEL_UNAVAILABLE")
    # Artifact profiles may have no registry UUID. Keep the unique execution
    # match so telemetry never needs to resolve a default or re-query later.
    runtime = await execution_provider("cloud", "embedding")
    return replace(runtime, registry_model_id=compatible[0].extra_options.get("registry_model_id"))
