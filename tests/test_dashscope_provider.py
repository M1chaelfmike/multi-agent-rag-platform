"""Offline tests for the managed Alibaba Cloud ordinary API preset."""

import asyncio
import socket
from unittest.mock import patch

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from app.schemas.dynamic_configuration import ConfigurationError, Replace
from app.schemas.providers import (
    PROVIDERS, PROVIDER_SCHEMA_VERSION, DashScopeSettings, ProviderSettings, provider_config_id,
)
from app.services import provider_configuration as config
from app.services.dynamic_configuration import DynamicConfiguration, _settings
from app.services.provider_transport import authorize, vetted_address


BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"


def test_vector_protocol_fields():
    from app.schemas.model_dispatch import CanonicalModelDraft
    from app.services.model_registry import ModelError, dashscope_embedding_payload, validate_reranking
    from app.services.provider_transport import dashscope_url

    base = "https://offline-fixture.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/"
    draft = CanonicalModelDraft(provider_id="dashscope", model_type="embedding",
                                api_model_name="text-embedding-v4", display_name="test", dimension=64)
    assert dashscope_url(base, "embeddings", draft.api_model_name) == base + "embeddings"
    assert dashscope_embedding_payload(draft.api_model_name, ["a"], draft.dimension)["dimensions"] == 64
    with pytest.raises(ModelError):
        dashscope_embedding_payload(draft.api_model_name, ["a"] * 11, 64)
    with pytest.raises(ModelError):
        dashscope_embedding_payload("qwen3.7-text-embedding-flash", ["a"], 2560)
    assert dashscope_url(base, "rerank", "qwen3-rerank") == (
        "https://offline-fixture.cn-beijing.maas.aliyuncs.com/compatible-api/v1/reranks")
    with pytest.raises(ConfigurationError):
        dashscope_url(base.replace("cn-beijing", "eu-central-1"), "rerank", "qwen3-rerank")
    with pytest.raises(ModelError):
        validate_reranking({"results": [{"index": 0, "relevance_score": 0.2}] * 2}, 2)


def test_configuration_round_trip():
    assert PROVIDERS["dashscope"].endpoint == BASE
    config_id = provider_config_id("dashscope")
    assert config_id == "provider.dashscope"
    settings = config.parse_candidate("dashscope", DashScopeSettings(endpoint=BASE + "/", timeout_seconds=12))
    assert str(settings.endpoint) == BASE and not settings.enabled
    raw = settings.model_dump(mode="json")
    assert _settings(config_id, PROVIDER_SCHEMA_VERSION, raw) == settings
    with pytest.raises(ValidationError):
        ProviderSettings(endpoint=BASE)
    secret = Replace(action="REPLACE", value="offline-placeholder")
    assert "offline-placeholder" not in secret.model_dump_json()
    row = dict(namespace="provider", schema_version=PROVIDER_SCHEMA_VERSION, config=raw,
               revision=1, updated_at=None, updated_by="admin")
    summary = DynamicConfiguration(None, None)._summary(config_id, row, {"api_key": secret})
    assert summary["credentials"] == {"api_key": "configured"}
    assert "offline-placeholder" not in str(summary)


def test_hosts():
    hosts = ["dashscope.aliyuncs.com", "dashscope-us.aliyuncs.com", "dashscope-intl.aliyuncs.com",
             "cn-hongkong.dashscope.aliyuncs.com"]
    trials = ["cn-beijing", "ap-southeast-1", "cn-hongkong"]
    hosts.extend(f"trial.{region}.maas.aliyuncs.com" for region in trials)
    hosts.extend(f"ws-12.{region}.maas.aliyuncs.com" for region in trials + ["ap-northeast-1", "us-east-1", "eu-central-1"])
    for host in hosts:
        url = f"https://{host.upper()}:443/compatible-mode/v1"
        assert authorize("dashscope", url) == ("https", host, 443)
    with patch.dict("os.environ", {"CDP_SETTINGS_PROBE_ALLOWED_HOSTS": ""}):
        with pytest.raises(ConfigurationError):
            authorize("deepseek", BASE)


def test_boundaries():
    invalid = ["10.0.0.1", "127.0.0.1", "other.aliyuncs.com", "coding.dashscope.aliyuncs.com",
               "dashscope.aliyuncs.com.evil.test", "ws.invalid.maas.aliyuncs.com",
               "a.b.cn-beijing.maas.aliyuncs.com", "trial.us-east-1.maas.aliyuncs.com",
               "trial.ap-northeast-1.maas.aliyuncs.com", "trial.eu-central-1.maas.aliyuncs.com",
               "coding-plan.cn-beijing.maas.aliyuncs.com", "token-plan.cn-beijing.maas.aliyuncs.com",
               "ws.cn-beijing.maas.aliyuncs.com.evil.test"]
    urls = [f"https://{host}/compatible-mode/v1" for host in invalid]
    urls.extend([BASE.replace("https:", "http:"), BASE.replace(".com/", ".com:8443/"),
                 BASE.replace("https://", "https://user@"), BASE + "?a=b", BASE + "#a", BASE + "/v1"])
    with patch("app.services.connection_diagnostics._is_host_allowlisted", return_value=True):
        for url in urls:
            with pytest.raises(ConfigurationError):
                authorize("dashscope", url)
    records = [(socket.AF_INET, 0, 0, "", ("192.168.1.2", 443))]
    with patch.object(socket, "getaddrinfo", return_value=records), pytest.raises(ConfigurationError):
        vetted_address("dashscope.aliyuncs.com", 443, None)


WORKSPACE = "https://ws-12.cn-beijing.maas.aliyuncs.com"


def page(ids=(), total=0, number=1, size=1):
    return {"success": True, "code": None, "message": None, "request_id": "mock",
            "output": {"models": [{"model": name} for name in ids], "total": total,
                       "page_no": number, "page_size": size}}


@pytest.mark.parametrize("status,body,error", [
    (200, page(), None), (200, {"models": []}, "PROVIDER_MODELS_RESPONSE_INVALID"),
    (401, {}, "PROVIDER_AUTH_FAILED"), (404, {}, "PROVIDER_MODELS_ROUTE_MISSING"),
    (302, {}, "PROVIDER_REDIRECT_DENIED"),
])
def test_probe_without_models(monkeypatch, status, body, error):
    calls = []

    def respond(request):
        calls.append((request.method, str(request.url)))
        assert request.headers["Authorization"] == "Bearer offline-placeholder"
        return httpx.Response(status, json=body, headers={"Location": BASE + "/other"})

    monkeypatch.setattr(config, "ProviderAsyncTransport", lambda policies: httpx.MockTransport(respond))
    settings = DashScopeSettings(endpoint=WORKSPACE + "/compatible-mode/v1/")
    pending = config.probe("dashscope", settings, {"api_key": SecretStr("offline-placeholder")})
    if error:
        with pytest.raises(ConfigurationError, match=error):
            asyncio.run(pending)
    else:
        assert asyncio.run(pending) == {"http_status": 200, "model_count": 0, "authenticated": True}
    assert calls == [("GET", WORKSPACE + "/api/v1/models?page_no=1&page_size=1")]


def query(monkeypatch, replies, *, discover=False, base=WORKSPACE, provider="dashscope"):
    def respond(request):
        assert request.method == "GET"
        assert request.url.host == httpx.URL(base).host
        if provider == "dashscope":
            assert request.url.path == "/api/v1/models"
            assert request.url.params["page_size"] == ("20" if discover else "1")
            assert int(request.url.params["page_no"]) == len(calls) + 1
        else:
            assert str(request.url) == base + "/models"
        calls.append(request.url)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply)
        return httpx.Response(200, json=reply)

    calls = []
    monkeypatch.setattr(config, "ProviderAsyncTransport", lambda policies: httpx.MockTransport(respond))
    settings = (DashScopeSettings(endpoint=base + "/compatible-mode/v1") if provider == "dashscope"
                else ProviderSettings(endpoint=base))
    credentials = {"api_key": SecretStr("offline-placeholder")}
    pending = (config.discover_dashscope_models(settings, credentials) if discover
               else config.probe(provider, settings, credentials))
    return asyncio.run(pending)


@pytest.mark.parametrize("host", ["dashscope-us.aliyuncs.com"] + [
    f"ws-12.{region}.maas.aliyuncs.com" for region in
    ("cn-beijing", "cn-hongkong", "ap-southeast-1", "ap-northeast-1", "eu-central-1")
])
def test_one_page(monkeypatch, host):
    assert query(monkeypatch, [page(["first"], 99)], base="https://" + host)["model_count"] == 99


@pytest.mark.parametrize("host", [
    "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "cn-hongkong.dashscope.aliyuncs.com",
    "trial.cn-beijing.maas.aliyuncs.com", "ws.us-east-1.maas.aliyuncs.com",
])
def test_no_host_fallback(monkeypatch, host):
    with pytest.raises(ConfigurationError, match="PROVIDER_MODELS_ROUTE_MISSING"):
        query(monkeypatch, [], base="https://" + host)


@pytest.mark.parametrize("reply,error", [
    (403, "PERMISSION_DENIED"), (429, "RATE_LIMITED"), (503, "UPSTREAM_FAILED"),
    (httpx.ReadTimeout("mock"), "TIMEOUT"),
    (dict(page(), success=False, code="Error", message="offline-placeholder"), "UPSTREAM_FAILED"),
])
def test_failed_query(monkeypatch, reply, error):
    with pytest.raises(ConfigurationError, match=error) as caught:
        query(monkeypatch, [reply])
    assert "offline-placeholder" not in str(caught.value)


@pytest.mark.parametrize("bad", [
    {}, dict(page(), success=1), dict(page(), request_id=[]), dict(page(), message={}),
    dict(page(), code=123), dict(page(), output=None), page([""], 1), page(["x"], 0),
    page([], -1), page([], True), page([], 1), page(size=0), page(number=2),
    *[{k: v for k, v in page().items() if k != missing} for missing in ("success", "message", "code", "output")],
])
def test_invalid_response(monkeypatch, bad):
    with pytest.raises(ConfigurationError, match="RESPONSE_INVALID"):
        query(monkeypatch, [bad])


def test_discovery(monkeypatch):
    ids = [str(i) for i in range(21)]
    assert query(monkeypatch, [page(size=20)], discover=True) == []
    replies = [page(ids[:20], 21, 1, 20), page(ids[20:], 21, 2, 20)]
    assert query(monkeypatch, replies, discover=True) == ids
    assert not replies


@pytest.mark.parametrize("second", [
    429, httpx.ReadTimeout("mock"), page(["x"], 21, 2, 20),
    page(["x", "y"], 22, 2, 20), page(["y"], 21, 1, 20),
])
def test_no_partial_catalog(monkeypatch, second):
    first = page(["x"] + [str(i) for i in range(19)], 21, 1, 20)
    with pytest.raises(ConfigurationError):
        query(monkeypatch, [first, second], discover=True)


def test_repeat_and_limit(monkeypatch):
    ids = [str(i) for i in range(20)]
    with pytest.raises(ConfigurationError, match="RESPONSE_INVALID"):
        query(monkeypatch, [page(ids, 40, i, 20) for i in (1, 2)], discover=True)
    replies = [page([f"{n}-{i}" for i in ids], 1001, n, 20) for n in range(1, 51)]
    with pytest.raises(ConfigurationError, match="PAGE_LIMIT"):
        query(monkeypatch, replies, discover=True)
    assert not replies


@pytest.mark.parametrize("provider", ["deepseek", "cloud", "local"])
def test_original_probe(monkeypatch, provider):
    base = PROVIDERS[provider].endpoint or "https://local.invalid/v1"
    monkeypatch.setattr("app.services.connection_diagnostics._is_host_allowlisted", lambda *args: True)
    assert query(monkeypatch, [{"data": [{"id": "mock"}]}], provider=provider, base=base)["model_count"] == 1


@pytest.mark.parametrize("enabled,status", [(False, None), (True, 200), (True, 401)])
def test_activation(monkeypatch, enabled, status):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from app.api import providers as api

    service = SimpleNamespace(draft_credentials=AsyncMock(return_value={"api_key": SecretStr("mock")}),
                              save=AsyncMock(return_value={}))
    monkeypatch.setattr(api, "get_dynamic_configuration", lambda: service)
    requests = []

    def respond(request):
        requests.append(request)
        assert not service.save.called
        return httpx.Response(status, json=page())

    monkeypatch.setattr(config, "ProviderAsyncTransport", lambda policies: httpx.MockTransport(respond))
    draft = SimpleNamespace(settings=DashScopeSettings(endpoint=WORKSPACE + "/compatible-mode/v1", enabled=enabled))
    pending = api._commit("dashscope", draft, "offline")
    if status == 401:
        with pytest.raises(ConfigurationError, match="AUTH_FAILED"):
            asyncio.run(pending)
        service.save.assert_not_called()
    else:
        assert asyncio.run(pending)["state"] == ("enabled" if enabled else "disabled")
        service.save.assert_awaited_once()
    assert len(requests) == int(enabled)


def test_directory_declaration(monkeypatch):
    from app.services import model_directory as directory

    monkeypatch.setattr(directory, "capability_adapter", lambda *args: ({}, "openai_vision"))
    directory.require_declarable_features(None, "dashscope", "chat", {}, ["streaming"])
    with pytest.raises(directory.DirectoryError, match="DECLARATION_UNSUPPORTED"):
        directory.require_declarable_features(None, "dashscope", "chat", {}, ["invalid"])


def test_contradictory_success(monkeypatch):
    with pytest.raises(ConfigurationError, match="RESPONSE_INVALID"):
        query(monkeypatch, [dict(page(), code="Denied")])
