"""Query attribution through managed selection, mock HTTP and the telemetry row."""
import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from app.services import document_management, embedding_profile, model_calls, provider_configuration as pc
from app.services import embedding_real_contract as contract
from app.services.embedding_profile import (
    compute_spec_for_computation, load_embedding_profile_catalog, profile_from_compute,
)
from app.services.multi_implementation_retrieval import RetrievalUnavailable
from app.services.retrieval_runtime import ManagedQueryEmbedding


@pytest.fixture
def execution(monkeypatch):
    selected = document_management.EmbeddingComputation(
        identity="siliconflow/provider-managed", provider="siliconflow",
        model=contract.MODEL, revision=contract.REVISION, dimension=64,
        metric="cosine", binding_revision=1, target_space="siliconflow-provider-managed/1",
        shard_size=128, extra_options={"native_dimension": 4096, "registry_model_id": str(uuid4())},
    )
    candidates = [selected]
    rows = []

    @asynccontextmanager
    async def transaction():
        yield object()

    async def enabled(conn):
        return candidates

    async def provider(name, capability):
        return pc.ExecutionProvider(name, "", 1, 10, 10, SecretStr("synthetic"), {})

    def respond(request):
        body = json.loads(request.content)
        return httpx.Response(200, json={
            "model": body["model"],
            "data": [{"index": 0, "embedding": [1.0] * body["dimensions"]}],
        })

    async def capture(engine, row):
        rows.append(row)

    monkeypatch.setattr(pc, "get_dynamic_configuration", lambda: SimpleNamespace(_transaction=transaction))
    monkeypatch.setattr(document_management, "enabled_embeddings", enabled)
    monkeypatch.setattr(embedding_profile, "enabled_embeddings", enabled)
    monkeypatch.setattr(pc, "execution_provider", provider)
    monkeypatch.setattr(pc.ExecutionProvider, "transport", lambda self: httpx.MockTransport(respond))
    monkeypatch.setattr(model_calls, "_write", capture)
    return selected, candidates, rows


def query(profile, resource_id=None):
    with model_calls.call_context(manager=object(), purpose="query_embedding",
                                  resource_id=resource_id, model_id=profile.registry_model_id):
        return asyncio.run(ManagedQueryEmbedding().embed(profile.computation(), "example"))


def test_document_and_multi_kb_share_identity_after_default_change(execution):
    selected, candidates, rows = execution
    history = profile_from_compute(compute_spec_for_computation(selected))
    assert history.registry_model_id is None
    document = uuid4()
    assert len(query(history, document)) == 64
    default_id = uuid4()
    other = document_management.EmbeddingComputation(
        identity="mock:sha256:1", provider="cdp.local.mock", model="counter",
        revision="cdp-mock-sha256/1", dimension=64, metric="cosine", binding_revision=0,
        target_space="mock-only/1", extra_options={"registry_model_id": str(default_id)},
    )
    candidates.append(other)
    defaults = {"kb_embedding_model_id": default_id, "kb_explicit": True}
    result = SimpleNamespace(mappings=lambda: SimpleNamespace(one_or_none=lambda: defaults))
    db = SimpleNamespace(scalar=AsyncMock(return_value=True), execute=AsyncMock(return_value=result))
    catalog = asyncio.run(load_embedding_profile_catalog(db))
    assert catalog.default_profile.registry_model_id == str(default_id)
    # A different revision with the same model and dimension cannot replace it.
    candidates.insert(0, replace(selected, revision="new-default", extra_options={
        "registry_model_id": str(uuid4()), "native_dimension": 4096,
    }))
    assert len(query(history, document)) == len(query(catalog.find(history.key))) == 64
    assert [row["resource_id"] for row in rows] == [str(document), str(document), None]
    assert all(row["model_id"] == selected.extra_options["registry_model_id"]
               and row["provider_id"] == "cloud" and row["purpose"] == "query_embedding"
               and row["success"] for row in rows)


def test_missing_identity_and_storage_failure_do_not_block_query(execution, monkeypatch):
    selected, candidates, rows = execution
    history = profile_from_compute(compute_spec_for_computation(selected))
    candidates[:] = [replace(selected, extra_options={"native_dimension": 4096})]
    assert len(query(history)) == 64
    assert rows[0]["model_id"] is None

    async def unavailable(*args):
        raise RuntimeError()

    monkeypatch.setattr(model_calls, "_write", unavailable)
    assert len(query(history)) == 64


@pytest.mark.parametrize("change", [
    {"revision": "changed"}, {"metric": "l2"}, {"target_space": "different"},
    {"provider": "different"}, {"identity": "different"}, {"extra_options": {"native_dimension": 32}},
])
def test_incompatible_candidate_cannot_supply_identity(execution, change):
    selected, candidates, rows = execution
    candidates[:] = [replace(selected, **change)]
    with pytest.raises(RetrievalUnavailable):
        query(profile_from_compute(compute_spec_for_computation(selected)))
    assert not rows
