"""Managed reranking must use the provider policy for the duration of the call."""

from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.services import provider_configuration, provider_transport, retrieval_runtime


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_managed_reranking_scopes_provider_policy(monkeypatch, failed):
    endpoint = "https://api.siliconflow.cn/v1"
    policies = {provider_transport.origin(endpoint): None}
    monkeypatch.setattr(provider_configuration, "bootstrap_store", lambda: type("Store", (), {"managed": True})())
    monkeypatch.setattr(provider_configuration, "capture_settings", AsyncMock(return_value=(object(), policies)))
    monkeypatch.setattr(retrieval_runtime, "_dynamic_siliconflow_settings",
                        AsyncMock(return_value=(endpoint, "test", 10)))
    previous = provider_transport.provider_endpoints.get()

    async def fake_rerank(model, *args, **kwargs):
        assert provider_transport.provider_endpoints.get() == policies
        if failed:
            raise TimeoutError()
        return [(1, 0.9), (0, 0.1)]

    monkeypatch.setattr(retrieval_runtime, "rerank", fake_rerank)
    from app.services import model_registry
    from pydantic import SecretStr
    admitted = model_registry.Model("cloud", "Qwen/Qwen3-Reranker-8B", "reranker", "siliconflow",
                                    endpoint, SecretStr("test"), registry_id=uuid4())
    monkeypatch.setattr(model_registry, "provider_model", lambda *a, **kw: admitted)
    info = retrieval_runtime.RerankerRuntimeInfo(admitted.registry_id, "cloud", admitted.model,
                                                 "Qwen", True, admitted=admitted)
    order, meta = await retrieval_runtime.execute_rerank(info, query="query", documents=["a", "b"])
    assert provider_transport.provider_endpoints.get() is previous
    assert meta["reranker_status"] == ("failed" if failed else "applied")
    assert meta["reranker_error"] == ("TimeoutError" if failed else None)
    assert order[0][0] == (0 if failed else 1)
