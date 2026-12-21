"""Synthetic content only. No target outside MockTransport may be contacted."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
from pydantic import SecretStr
import pytest

from app.schemas.dynamic_configuration import ConfigurationError
from app.services import model_registry as registry, provider_configuration as providers
from app.services.mineru_client import MinerUClient
from app.services.model_egress import content_scope, check_query, DENIED, require_target
from app.services.multi_implementation_retrieval import RetrievalUnavailable
from app.services.retrieval_runtime import execute_rerank, RerankerRuntimeInfo
from app.services.siliconflow_embedding import embed_once

BASE = "https://fixture.invalid/v1"


@pytest.fixture
def requests(monkeypatch):
    calls = []

    async def send(request):
        calls.append(request.url.host)
        return httpx.Response(200, json={"usage": {"prompt_tokens": 4}, "results": [
            {"index": 0, "relevance_score": 0.7}, {"index": 1, "relevance_score": 0.4}]})

    transport = httpx.MockTransport(send)

    @asynccontextmanager
    async def client():
        async with httpx.AsyncClient(transport=transport) as http:
            yield http

    monkeypatch.setattr(registry, "model_http_client", client)
    monkeypatch.setenv("CDP_SETTINGS_PROBE_ALLOWED_HOSTS", "fixture.invalid:443")
    monkeypatch.setenv("CDP_PROVIDER_LOCAL_NETWORKS", "10.20.0.0/16")
    monkeypatch.delenv("CDP_CONFIDENTIAL_TARGETS", raising=False)
    return calls, transport


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["chat", "vlm_caption", "reranker"])
@pytest.mark.parametrize("provider", ["local", "cloud"])
async def test_ordinary_authorization_cannot_release_private_content(requests, provider, purpose):
    calls, _ = requests
    model = registry.Model(provider, "local", purpose, "openai", BASE, SecretStr(""), max_retries=3)
    with content_scope(False, True), content_scope(False):
        with pytest.raises(ConfigurationError, match=DENIED):
            await registry.post_model(model, "chat/completions", {}, 2)
    assert calls == []


@pytest.mark.asyncio
async def test_mixed_query_embedding_rerank_and_parser_zero_egress(requests):
    calls, transport = requests
    with content_scope(False, True):
        with pytest.raises(RetrievalUnavailable) as denied:
            check_query(SimpleNamespace(provider="siliconflow"))
        assert denied.value.code == DENIED
        with pytest.raises(ConfigurationError, match=DENIED):
            await embed_once(["synthetic"], api_key="fixture", dimension=1024, transport=transport)
        with pytest.raises(ConfigurationError, match=DENIED):
            MinerUClient(SimpleNamespace(MINERU_API_BASE_URL=BASE), transport=transport)
        rerank = AsyncMock()
        info = RerankerRuntimeInfo(uuid4(), "cloud", "test", "test", True)
        order, meta = await execute_rerank(info, query="synthetic", documents=["a", "b"], transport=rerank)
        assert order == [(0, None), (1, None)] and meta["reranker_error"] == DENIED
        rerank.assert_not_awaited()
    assert calls == []


@pytest.mark.asyncio
async def test_local_approval_is_exact_and_checked_on_every_retry(monkeypatch, requests):
    calls, transport = requests
    monkeypatch.setenv("CDP_CONFIDENTIAL_TARGETS", "local=" + BASE + ",mineru=" + BASE)
    with content_scope(True):
        for provider, endpoint in [("cloud", BASE), ("local", BASE + "/other"), ("mineru_vlm", BASE)]:
            with pytest.raises(ConfigurationError, match=DENIED):
                require_target(provider, endpoint)
        with pytest.raises(ConfigurationError, match=DENIED):
            MinerUClient(SimpleNamespace(MINERU_API_BASE_URL=BASE, MINERU_VLM_SERVER_URL=BASE), transport=transport)
        model = registry.Model("local", "test", "chat", "llama_cpp", BASE, SecretStr(""))
        await registry.post_model(model, "chat/completions", {}, 3)
        async def retry(request):
            calls.append(request.url.host)
            monkeypatch.delenv("CDP_CONFIDENTIAL_TARGETS")
            return httpx.Response(503)
        monkeypatch.setattr(transport, "handler", retry)
        with pytest.raises(ConfigurationError, match=DENIED):
            await registry.post_model(model, "chat/completions", {}, 3)
    assert calls == ["fixture.invalid", "fixture.invalid"]


@pytest.mark.asyncio
async def test_directory_discovery_is_explicit_and_returns_only_ids(monkeypatch):
    config = SimpleNamespace(reference=SimpleNamespace(schema_version=providers.PROVIDER_SCHEMA_VERSION),
        settings=SimpleNamespace(endpoint="https://api.siliconflow.cn/v1"), credentials={"api_key": SecretStr("fixture")})
    monkeypatch.setattr(providers, "get_dynamic_configuration", lambda: SimpleNamespace(resolve=AsyncMock(return_value=config)))
    async def send(self, request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "test", "untrusted": "ignored"}]})
    monkeypatch.setattr(providers.ProviderAsyncTransport, "handle_async_request", send)
    assert await providers.discover_models("cloud") == ["test"]


@pytest.mark.asyncio
async def test_valid_local_reranking_after_cloud_query(monkeypatch, requests):
    from app.services.retrieval_runtime import execute_rerank
    calls, _ = requests
    check_query(SimpleNamespace(provider="siliconflow"))
    mid = uuid4()
    model = registry.Model("local", "fixture", "reranker", "llama_cpp_rerank", BASE,
                           SecretStr(""), registry_id=mid)
    monkeypatch.setattr(registry, "provider_model", lambda *a, **kw: model)
    info = RerankerRuntimeInfo(mid, "local", "fixture", "fixture", True, admitted=model)
    order, meta = await execute_rerank(info, query="query", documents=["x", "y"])
    assert meta["reranked"] and order == [(0, 0.7), (1, 0.4)]
    assert calls == ["fixture.invalid"]


@pytest.mark.asyncio
async def test_mid_job_reclassification_cannot_be_lowered(requests):
    from app.services.model_egress import worker_resource, recheck_worker
    calls, transport = requests
    session = SimpleNamespace(scalar=AsyncMock(side_effect=[False, True, False]))

    @asynccontextmanager
    async def factory():
        yield session

    with worker_resource(factory, uuid4()), content_scope(False):
        await recheck_worker()
        for _ in range(2):
            with pytest.raises(ConfigurationError, match=DENIED):
                await embed_once(["synthetic"], api_key="fixture", dimension=1024, transport=transport)
    assert calls == []
    assert session.scalar.await_count == 2


@pytest.mark.asyncio
async def test_storage_delay_cannot_turn_success_into_provider_timeout(monkeypatch, requests):
    import asyncio
    from app.services import model_calls

    async def delayed_failure(engine, row):
        await asyncio.sleep(0.15)
        raise RuntimeError("synthetic")

    monkeypatch.setattr(model_calls, "_write", delayed_failure)
    model = registry.Model("local", "test", "chat", "llama_cpp", BASE, SecretStr(""))
    with model_calls.call_context(manager="fixture"):
        response = await registry.post_model(model, "chat/completions", {}, 0.1)
    assert response["usage"]["prompt_tokens"] == 4
    assert requests[0] == ["fixture.invalid"]
